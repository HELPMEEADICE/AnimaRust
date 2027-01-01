//! First self-attention from a single fixed BF16 input to the output projection.
//! Checks run after the last projection, with no reference tensor reinjection.
use super::{
    config,
    lt::{Dtype, Session},
    norm,
    profile::Capture,
    projection::Fixture,
};
use anyhow::{Result, ensure};
use cudarc::driver::*;
use std::{path::Path, sync::Arc};
const ELEMENTS: usize = 2 * 1024 * 2048;

pub struct Chain<'a> {
    trace: Fixture<'a>,
    lt: Session,
    packed: CudaSlice<u16>,
}
pub type Inputs = [CudaSlice<u16>; 3];

impl<'a> Chain<'a> {
    pub fn new(stream: &Arc<CudaStream>, root: &'a Path) -> Result<Self> {
        let trace = Fixture::new(root, Dtype::BF16)?;
        let mut lt = Session::new(stream)?;
        let x = stream.clone_htod(&trace.activation("self_attn.q_proj.in", 2048)?.repeat(2))?;
        let mut all = Vec::with_capacity(3 * 2048 * 2048);
        for key in ["q", "k", "v"] {
            all.extend(trace.weight(&format!("self_attn.{key}_proj"), &[2048, 2048])?);
        }
        let w = stream.clone_htod(&all)?;
        let packed = lt.project(&x, &w, [2048, 6144, 2048], Dtype::BF16, None)?;
        Ok(Self { trace, lt, packed })
    }

    pub fn inputs(&self, module: &Arc<CudaModule>) -> Result<Inputs> {
        let stream = self.packed.stream();
        let qw = stream.clone_htod(&self.trace.weight("self_attn.q_norm", &[128])?)?;
        let kw = stream.clone_htod(&self.trace.weight("self_attn.k_norm", &[128])?)?;
        inputs(
            module,
            &self.packed,
            &qw,
            &kw,
            &norm::table(stream)?,
            &Capture::default(),
        )
    }

    pub fn finish(&mut self, module: &Arc<CudaModule>, output: &CudaSlice<u16>) -> Result<usize> {
        let stream = self.packed.stream();
        let nhd = transpose(module, output, false, &Capture::default())?;
        let w = stream.clone_htod(&self.trace.weight("self_attn.output_proj", &[2048, 2048])?)?;
        let projected = self
            .lt
            .project(&nhd, &w, [2048, 2048, 2048], Dtype::BF16, None)?;
        let packed = stream.clone_dtoh(&self.packed)?;
        let mut errors = 0;
        for (i, key) in ["q", "k", "v"].iter().enumerate() {
            let rows = packed
                .chunks_exact(6144)
                .flat_map(|row| row[i * 2048..(i + 1) * 2048].iter().copied());
            errors += self.diff(&format!("self_attn.{key}_proj"), rows)?;
        }
        errors += self.diff(
            "self_attn.output_proj.in",
            stream.clone_dtoh(&nhd)?.into_iter(),
        )?;
        errors += self.diff(
            "self_attn.output_proj",
            stream.clone_dtoh(&projected)?.into_iter(),
        )?;
        Ok(errors)
    }

    fn diff(&self, key: &str, values: impl Iterator<Item = u16>) -> Result<usize> {
        let reference = self.trace.activation(key, 2048)?;
        let mut count = 0;
        let mut errors = 0;
        for x in values {
            let y = reference[count % reference.len()];
            if x != y {
                if errors < 2 {
                    eprintln!("{key}: index={count} got={x:04x} expected={y:04x}");
                }
                errors += 1;
            }
            count += 1;
        }
        ensure!(count == ELEMENTS, "incomplete projection");
        println!("{key} mismatches={errors}/{count}");
        Ok(errors)
    }
}

pub fn inputs(
    module: &Arc<CudaModule>,
    packed: &CudaSlice<u16>,
    qw: &CudaSlice<u16>,
    kw: &CudaSlice<u16>,
    table: &CudaSlice<f32>,
    capture: &Capture,
) -> Result<Inputs> {
    let stream = packed.stream();
    ensure!(
        packed.len() == 3 * ELEMENTS
            && qw.len() == 128
            && kw.len() == 128
            && table.len() == 1024 * 128
            && Arc::ptr_eq(stream, qw.stream())
            && Arc::ptr_eq(stream, kw.stream())
            && Arc::ptr_eq(stream, table.stream()),
        "invalid RMS RoPE inputs"
    );
    let f = module.load_function("sage_norm")?;

    let normalized = |index: u32, gamma: &CudaSlice<u16>| -> Result<CudaSlice<u16>> {
        let mut out = stream.alloc_zeros(ELEMENTS)?;
        let _event = capture.begin(
            stream,
            if index == 0 {
                "sage.q_rms_rope"
            } else {
                "sage.k_rms_rope"
            },
        )?;
        // SAFETY: the two callers select Q/K at offsets 0 and 2048 of
        // packed [2048,6144]. Each warp owns 128 lanes of output data.
        // Gamma has 128 elements and table is 1024x128 FP32. Naturally
        // aligned device allocations share the stream and cudarc's
        // guards order accesses before reclamation, including on error.
        unsafe {
            stream
                .launch_builder(&f)
                .arg(packed)
                .arg(gamma)
                .arg(table)
                .arg(&mut out)
                .arg(&index)
                .launch(config(4096, 2, 1, 128))?;
        }
        Ok(out)
    };
    Ok([
        normalized(0, qw)?,
        normalized(2048, kw)?,
        transpose(module, packed, true, capture)?,
    ])
}

pub fn transpose(
    module: &Arc<CudaModule>,
    input: &CudaSlice<u16>,
    from_v: bool,
    capture: &Capture,
) -> Result<CudaSlice<u16>> {
    let stream = input.stream();
    let f = module.load_function(if from_v { "sage_v_hnd" } else { "sage_out_nhd" })?;
    ensure!(
        input.len() == if from_v { 3 * ELEMENTS } else { ELEMENTS },
        "unexpected transpose input"
    );
    let mut out = stream.alloc_zeros(ELEMENTS)?;
    let _event = capture.begin(stream, if from_v { "sage.v_hnd" } else { "sage.out_nhd" })?;
    // SAFETY: each thread copies a unique 16-byte vector. A row has 128
    // BF16 channels, the packed V offset and both strides are multiples of
    // 16 bytes. All bounded offsets refer to disjoint aligned allocations
    // in this context. Stream ordering protects lifetime up to completion.
    unsafe {
        stream
            .launch_builder(&f)
            .arg(input)
            .arg(&mut out)
            .launch(config(2048, 1, 1, 256))?;
    }
    Ok(out)
}

pub fn layouts() -> String {
    let mut src = String::new();
    for (name, stride, base, read, write) in [
        ("sage_v_hnd", 6144, 4096, "n", "h"),
        ("sage_out_nhd", 2048, 0, "h", "n"),
    ] {
        src.push_str(&format!(
            r#"
.visible .entry {name}(.param .u64 src, .param .u64 dst)
.reqntid 256,1,1
{{
    .reg .u64 %in,%out;
    .reg .u32 %token,%head,%lane,%n,%h,%r<4>;
    ld.param.u64 %in,[src];
    ld.param.u64 %out,[dst];
    mov.u32 %token,%ctaid.x;
    mov.u32 %lane,%tid.x;
    mad.lo.u32 %n,%token,{stride},{base};
    mad.lo.u32 %n,%lane,8,%n;
    shr.u32 %head,%lane,4;
    and.b32 %lane,%lane,15;
    mad.lo.u32 %h,%head,1024,%token;
    shr.u32 %head,%token,10;
    mad.lo.u32 %h,%head,15360,%h;
    mul.lo.u32 %h,%h,128;
    mad.lo.u32 %h,%lane,8,%h;
    mad.wide.u32 %in,%{read},2,%in;
    mad.wide.u32 %out,%{write},2,%out;
    ld.global.v4.b32 {{%r0,%r1,%r2,%r3}},[%in];
    st.global.v4.b32 [%out],{{%r0,%r1,%r2,%r3}};
    ret;
}}
"#
        ));
    }
    src
}
