//! First self-attention from a single fixed BF16 input to the output projection.
//! Checks run after the last projection, with no reference tensor reinjection.
use super::{
    block::Grid,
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
            &norm::table(stream, &norm::angles(stream)?, Grid::REFERENCE)?,
            &Capture::default(),
            Grid::REFERENCE,
        )
    }

    pub fn finish(&mut self, module: &Arc<CudaModule>, output: &CudaSlice<u16>) -> Result<usize> {
        let stream = self.packed.stream();
        let nhd = transpose(
            module,
            output,
            Layout::Attention,
            &Capture::default(),
            Grid::REFERENCE,
        )?;
        let w = stream.clone_htod(&self.trace.weight("self_attn.output_proj", &[2048, 2048])?)?;
        let projected = self
            .lt
            .project(&nhd, &w, [2048, 2048, 2048], Dtype::BF16, None)?;
        let packed = stream.clone_dtoh(&self.packed)?;
        let mut errors = 0;
        for (i, key) in ["q", "k", "v"].iter().enumerate() {
            let rows = packed
                .as_chunks::<6144>()
                .0
                .iter()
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

pub(super) fn inputs(
    module: &Arc<CudaModule>,
    packed: &CudaSlice<u16>,
    qw: &CudaSlice<u16>,
    kw: &CudaSlice<u16>,
    table: &CudaSlice<f32>,
    capture: &Capture,
    grid: Grid,
) -> Result<Inputs> {
    let stream = packed.stream();
    ensure!(
        packed.len() == 3 * grid.words()
            && qw.len() == 128
            && kw.len() == 128
            && table.len() == grid.tokens() * 128
            && Arc::ptr_eq(stream, qw.stream())
            && Arc::ptr_eq(stream, kw.stream())
            && Arc::ptr_eq(stream, table.stream()),
        "invalid RMS RoPE inputs"
    );
    let f = module.load_function("sage_norm")?;

    let normalized = |index: u32, gamma: &CudaSlice<u16>| -> Result<CudaSlice<u16>> {
        let mut out = stream.alloc_zeros(grid.words())?;
        let _event = capture.begin(
            stream,
            if index == 0 {
                "sage.q_rms_rope"
            } else {
                "sage.k_rms_rope"
            },
        )?;
        // SAFETY: the two callers select Q/K at offsets 0 and 2048 of
        // packed [2*M,6144]. Four warps process four distinct 128-channel
        // heads per block. Gamma has 128 elements and table is Mx128 FP32.
        // Grid bounds M to 4096, keeping offsets within u32. Naturally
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
                .arg(&(grid.tokens() as u32))
                .launch(config(4 * grid.tokens(), 2, 1, 128))?;
        }
        Ok(out)
    };
    Ok([
        normalized(0, qw)?,
        normalized(2048, kw)?,
        transpose(module, packed, Layout::PackedV, capture, grid)?,
    ])
}

pub(super) enum Layout {
    PackedV,
    Query,
    Attention,
}

pub(super) fn transpose(
    module: &Arc<CudaModule>,
    input: &CudaSlice<u16>,
    layout: Layout,
    capture: &Capture,
    grid: Grid,
) -> Result<CudaSlice<u16>> {
    let stream = input.stream();
    let m = grid.tokens();
    // The fused attention kernel pads every head independently. Raw Q and
    // V are compact, including the unpadded Q consumed by a diagnostic dump.
    let (name, event, pitch, expected) = match layout {
        Layout::PackedV => ("sage_v_hnd", "sage.v_hnd", m, 3 * grid.words()),
        Layout::Query => ("sage_out_nhd", "sage.out_nhd", m, grid.words()),
        Layout::Attention => {
            let pitch = m.next_multiple_of(128);
            ("sage_out_nhd", "sage.out_nhd", pitch, 2 * pitch * 2048)
        }
    };
    ensure!(input.len() == expected, "unexpected transpose input");
    let f = module.load_function(name)?;
    let mut out = stream.alloc_zeros(grid.words())?;
    let _event = capture.begin(stream, event)?;
    // SAFETY: each CTA copies one real token of one branch, 256 unique
    // 16-byte vectors. HND head stride is pitch*128 words with M<=pitch<=4096.
    // Both NHD strides and the packed V offset are multiples of 16 bytes.
    // All bounded offsets refer to disjoint aligned allocations in this
    // context. Stream ordering protects lifetime up to completion.
    unsafe {
        stream
            .launch_builder(&f)
            .arg(input)
            .arg(&mut out)
            .arg(&(pitch as u32))
            .launch(config(m, 2, 1, 256))?;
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
.visible .entry {name}(.param .u64 src, .param .u64 dst, .param .u32 pitch)
.reqntid 256,1,1
{{
    .reg .u64 %in,%out;
    .reg .u32 %token,%head,%lane,%n,%h,%b,%m,%pitch,%r<4>;
    ld.param.u64 %in,[src];
    ld.param.u64 %out,[dst];
    ld.param.u32 %pitch,[pitch];
    mov.u32 %token,%ctaid.x;
    mov.u32 %b,%ctaid.y;
    mov.u32 %m,%nctaid.x;
    mov.u32 %lane,%tid.x;
    mad.lo.u32 %n,%b,%m,%token;
    mad.lo.u32 %n,%n,{stride},{base};
    mad.lo.u32 %n,%lane,8,%n;
    shr.u32 %head,%lane,4;
    and.b32 %lane,%lane,15;
    mad.lo.u32 %head,%b,16,%head;
    mad.lo.u32 %h,%head,%pitch,%token;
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

#[test]
#[ignore = "requires an SM89 CUDA device"]
fn sage_padded_output_layout() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    ensure!(ctx.compute_capability()? == (8, 9), "requires SM89");
    let stream = ctx.default_stream();
    let module = ctx.load_module(cudarc::nvrtc::Ptx::from_src(super::generated_ptx()))?;
    let grid = Grid::checked(832, 1216)?;
    let m = grid.tokens();
    let pitch = m.next_multiple_of(128);
    let mut hnd = vec![u16::MAX; 32 * pitch * 128];
    for (head, slab) in hnd.chunks_exact_mut(pitch * 128).enumerate() {
        for (i, x) in slab[..m * 128].iter_mut().enumerate() {
            *x = ((head * 101 + i) % 65535) as u16;
        }
    }
    let input = stream.clone_htod(&hnd)?;
    let nhd = transpose(
        &module,
        &input,
        Layout::Attention,
        &Capture::default(),
        grid,
    )?;
    let words = stream.clone_dtoh(&nhd)?;
    assert_eq!(words.len(), grid.words());
    for (i, chunk) in words.as_chunks::<128>().0.iter().enumerate() {
        let head = i / (16 * m) * 16 + i % 16;
        let row = i / 16 % m;
        let first = (head * pitch + row) * 128;
        assert_eq!(chunk, &hnd[first..first + 128]);
    }
    Ok(())
}
