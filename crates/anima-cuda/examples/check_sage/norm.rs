//! First-block image Q/K in the 512² SM89 probe. Each warp normalizes
//! one 128-channel head, rotates split halves and writes Sage's HND layout.
use anyhow::Result;
use cudarc::{driver::*, nvrtc::Ptx};
use half::f16;
use std::{fmt::Write, sync::Arc};
#[cfg(not(anima_embedded_ptx))]
#[path = "../../src/source.rs"]
mod source;

/// Same 44/42/42 split and frequency rounding as the model's spatial_phases.
/// One frame has zero temporal phase. Each table row is [cos(64), sin(64)].
pub fn table(stream: &Arc<CudaStream>) -> Result<CudaSlice<f32>> {
    let half = |x| f16::from_f32(x).to_f32();
    let theta = 10000. * 4f32.powf(42. / 40.);
    let freq =
        std::array::from_fn::<_, 21, _>(|j| half(1. / half(theta.powf(half(j as f32 / 21.)))));
    let mut phases = vec![0.; 1024 * 64];
    for (index, row) in phases.as_chunks_mut::<64>().0.iter_mut().enumerate() {
        for (start, pos) in [(22, index / 32), (43, index % 32)] {
            for (j, &f) in freq.iter().enumerate() {
                row[start + j] = pos as f32 * f;
            }
        }
    }
    // Reuse the CUDA backend's image_angles on this same stream. Host
    // sin_cos perturbs values near BF16 rounding boundaries in RoPE.
    #[cfg(anima_embedded_ptx)]
    let ptx = Ptx::from_src(include_str!(concat!(env!("OUT_DIR"), "/compute_80.ptx")));
    #[cfg(not(anima_embedded_ptx))]
    let ptx: Ptx = cudarc::nvrtc::compile_ptx_with_opts(
        source::SOURCE,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_80"),
            ..Default::default()
        },
    )?;
    let module = stream.context().load_module(ptx)?;
    let f = module.load_function("image_angles")?;
    let input = stream.clone_htod(&phases)?;
    let mut out = stream.alloc_zeros(1024 * 128)?;
    // SAFETY: the 65536 threads read one FP32 phase and write two
    // non-overlapping aligned entries per lane, one in each half row.
    // All buffers share the stream, synchronized before dropping the module.
    unsafe {
        stream
            .launch_builder(&f)
            .arg(&input)
            .arg(&mut out)
            .arg(&65536i32)
            .launch(LaunchConfig::for_num_elems(65536))?;
    }
    stream.synchronize()?;
    Ok(out)
}

/// Grid (4096, B, 1), block (128, 1, 1). Four disjoint, naturally aligned
/// buffers: BF16 [B,1024,3,16,128], BF16 [128], FP32 [1024,128] from table(),
/// BF16 [B,16,1024,128]. The probe launches once for Q and once for K.
pub fn ptx() -> String {
    let mut code = String::from(
        r#"
.visible .entry sage_norm(
    .param .u64 input, .param .u64 weight,
    .param .u64 table, .param .u64 output, .param .u32 offset
)
.reqntid 128, 1, 1
{
    .reg .b64 %in,%w,%trig,%out;
    .reg .u32 %b,%thread,%lane,%row,%head,%token,%index;
    .reg .b16 %zero,%h<4>,%wh<4>;
    .reg .f32 %x<4>,%scale<4>,%sum,%tmp,%inv,%c,%s,%a,%z;
    ld.param.u64 %in,[input];
    ld.param.u64 %w,[weight];
    ld.param.u64 %trig,[table];
    ld.param.u64 %out,[output];
    mov.u32 %b,%ctaid.y;
    mov.u32 %thread,%tid.x;
    mov.u32 %row,%ctaid.x;
    and.b32 %lane,%thread,31;
    shr.u32 %thread,%thread,5;
    mad.lo.u32 %row,%row,4,%thread;
    and.b32 %head,%row,15;
    shr.u32 %token,%row,4;
    mad.lo.u32 %index,%b,16384,%row;
    mad.lo.u32 %index,%index,128,%lane;
    shr.u32 %thread,%index,11;
    mad.lo.u32 %index,%thread,4096,%index;
    ld.param.u32 %thread,[offset];
    add.u32 %index,%index,%thread;
    mad.wide.u32 %in,%index,2,%in;
    mad.wide.u32 %w,%lane,2,%w;
    mad.lo.u32 %index,%token,128,%lane;
    mad.wide.u32 %trig,%index,4,%trig;
    mad.lo.u32 %index,%b,16,%head;
    mad.lo.u32 %index,%index,1024,%token;
    mad.lo.u32 %index,%index,128,%lane;
    mad.wide.u32 %out,%index,2,%out;
    mov.b16 %zero,0;
    mov.f32 %sum,0f00000000;
"#,
    );
    // Lane i covers i + {0,32,64,96}. Keep the sequential partial sum
    // and the high-to-low XOR tree before normalizing in FP32.
    for i in 0..4 {
        let offset = 64 * i;
        writeln!(
            code,
            r#"    ld.global.b16 %h{i},[%in+{offset}];
    ld.global.b16 %wh{i},[%w+{offset}];
    mov.b32 %x{i},{{%zero,%h{i}}};
    mov.b32 %scale{i},{{%zero,%wh{i}}};
    fma.rn.f32 %sum,%x{i},%x{i},%sum;"#
        )
        .unwrap();
    }
    for delta in [16, 8, 4, 2, 1] {
        writeln!(
            code,
            r#"    shfl.sync.bfly.b32 %tmp,%sum,{delta},31,0xffffffff;
    add.rn.f32 %sum,%sum,%tmp;"#
        )
        .unwrap();
    }
    code.push_str(
        r#"    fma.rn.f32 %sum,%sum,0f3c000000,0f358637bd;
    rsqrt.approx.f32 %inv,%sum;
"#,
    );
    // The BF16 boundary after multiplying gamma is observable in RoPE.
    for i in 0..4 {
        writeln!(
            code,
            r#"    mul.rn.f32 %x{i},%x{i},%inv;
    mul.rn.f32 %x{i},%x{i},%scale{i};
    cvt.rn.bf16.f32 %h{i},%x{i};
    mov.b32 %x{i},{{%zero,%h{i}}};"#
        )
        .unwrap();
    }
    for i in 0..2 {
        let j = i + 2;
        writeln!(
            code,
            r#"    ld.global.f32 %c,[%trig+{}];
    ld.global.f32 %s,[%trig+{}];
    mul.rn.f32 %a,%x{j},%s;
    mul.rn.f32 %z,%x{j},%c;
    neg.f32 %a,%a;
    fma.rn.f32 %a,%x{i},%c,%a;
    fma.rn.f32 %z,%x{i},%s,%z;
    cvt.rn.bf16.f32 %h{i},%a;
    cvt.rn.bf16.f32 %h{j},%z;
    st.global.b16 [%out+{}],%h{i};
    st.global.b16 [%out+{}],%h{j};"#,
            i * 128,
            j * 128,
            i * 64,
            j * 64
        )
        .unwrap();
    }
    code.push_str("    ret;\n}\n");
    code
}
