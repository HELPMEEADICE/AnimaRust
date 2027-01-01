//! SM89 per-thread quantization. The Rust generator specializes the row
//! mapping for Q and K. No CUDA compiler is required at run time.
//! BF16 input and centered K use n rows per head (1..32768). INT8 output
//! uses pitch rows, rounded up to 128 for Q or 64 for K. Launch 128 threads
//! per scale, with grid (pitch / 4 or pitch / 16, batch * heads, 1).
use std::fmt::Write;

pub fn ptx() -> String {
    let mut source = String::from(MEAN);
    for query in [true, false] {
        source.push_str(&quant(query));
    }
    source
}

// Sixteen warps reduce disjoint token stripes of 32 adjacent channels.
// Each thread issues four independent loads before consuming them. The
// final warp performs a fixed-order FP32 sum before one BF16 conversion.
const MEAN: &str = r#"
.visible .entry mean_k(.param .u64 input, .param .u64 mean, .param .u32 n)
.reqntid 512, 1, 1
{
  .reg .b64 %p<4>;
  .reg .b32 %r<16>;
  .reg .b16 %h;
  .reg .f32 %f<6>;
  .reg .pred %again,%valid<4>;
  .shared .align 4 .f32 partial[512];
  ld.param.u64 %p0,[input];
  ld.param.u64 %p1,[mean];
  ld.param.u32 %r0,[n];
  mov.u32 %r1,%ctaid.x;
  mov.u32 %r2,%tid.x;
  and.b32 %r3,%r2,31;
  shr.u32 %r4,%r2,5;
  mad.lo.u32 %r5,%r1,32,%r3;
  mul.wide.u32 %p2,%r5,2;
  add.u64 %p1,%p1,%p2;
  shr.u32 %r6,%r1,2;
  mad.lo.u32 %r6,%r6,%r0,%r4;
  and.b32 %r5,%r5,127;
  mul.wide.u32 %p2,%r6,256;
  mad.wide.u32 %p2,%r5,2,%p2;
  add.u64 %p0,%p0,%p2;
  mov.f32 %f0,0f00000000;
  mov.u32 %r7,0;
  and.b32 %r13,%r0,0xffffffc0;
  setp.eq.u32 %again,%r13,0;
  @%again bra.uni tail;
loop:
  ld.global.u16 %r8,[%p0];
  ld.global.u16 %r9,[%p0+4096];
  ld.global.u16 %r10,[%p0+8192];
  ld.global.u16 %r11,[%p0+12288];
consume:
  shl.b32 %r8,%r8,16;
  shl.b32 %r9,%r9,16;
  shl.b32 %r10,%r10,16;
  shl.b32 %r11,%r11,16;
  mov.b32 %f1,%r8;
  mov.b32 %f2,%r9;
  mov.b32 %f3,%r10;
  mov.b32 %f4,%r11;
  add.rn.f32 %f0,%f0,%f1;
  add.rn.f32 %f0,%f0,%f2;
  add.rn.f32 %f0,%f0,%f3;
  add.rn.f32 %f0,%f0,%f4;
  add.u64 %p0,%p0,16384;
  add.u32 %r7,%r7,64;
  setp.lt.u32 %again,%r7,%r13;
  @%again bra.uni loop;
  setp.ge.u32 %again,%r7,%r0;
  @%again bra.uni finish;
tail:
  // The last stripe starts at row r7 + warp. Every warp must reach
  // the barrier below, including warps with no remaining rows.
  sub.s32 %r14,%r0,%r7;
  sub.s32 %r14,%r14,%r4;
  setp.gt.s32 %valid0,%r14,0;
  setp.gt.s32 %valid1,%r14,16;
  setp.gt.s32 %valid2,%r14,32;
  setp.gt.s32 %valid3,%r14,48;
  mov.u32 %r8,0;
  mov.u32 %r9,0;
  mov.u32 %r10,0;
  mov.u32 %r11,0;
  @%valid0 ld.global.u16 %r8,[%p0];
  @%valid1 ld.global.u16 %r9,[%p0+4096];
  @%valid2 ld.global.u16 %r10,[%p0+8192];
  @%valid3 ld.global.u16 %r11,[%p0+12288];
  bra.uni consume;
finish:
  mov.u32 %r12,partial;
  mad.lo.u32 %r12,%r2,4,%r12;
  st.shared.f32 [%r12],%f0;
  bar.sync 0;
  setp.ne.u32 %again,%r4,0;
  @%again ret;
  mov.u32 %r7,1;
merge:
  add.u32 %r12,%r12,128;
  ld.shared.f32 %f1,[%r12];
  add.rn.f32 %f0,%f0,%f1;
  add.u32 %r7,%r7,1;
  setp.lt.u32 %again,%r7,16;
  @%again bra merge;
  cvt.rn.f32.u32 %f2,%r0;
  // Torch multiplies by an FP32 reciprocal. Dividing the sum directly
  // can land on the opposite side of a BF16 midpoint (e.g. N=1008).
  rcp.rn.f32 %f2,%f2;
  mul.rn.f32 %f3,%f0,%f2;
  cvt.rn.bf16.f32 %h,%f3;
  st.global.b16 [%p1],%h;
  ret;
}
"#;

fn quant(query: bool) -> String {
    // Each CTA owns a scale. Q picks every eighth row of a 32-row
    // warp tile. K picks adjacent pairs every eight rows of a 64-row tile.
    let (name, groups, rows, paired) = if query {
        ("q", 8, 4, 1)
    } else {
        ("k", 4, 16, 2)
    };
    let mut loads = String::new();
    let mut tail = String::new();
    let mut stores = String::new();
    for i in 0..rows {
        let row = i / paired * 8 + i % paired;
        let addr = row * 128;
        for (code, guard) in [(&mut loads, ""), (&mut tail, "@%valid ")] {
            if !guard.is_empty() {
                writeln!(code, "  setp.gt.s32 %valid,%left,{row};\n  mov.u32 %r8,0;").unwrap();
            }
            writeln!(
                code,
                r#"  {guard}ld.global.u16 %r8,[%p0+{}];
  shl.b32 %r8,%r8,16;
  mov.b32 %x{i},%r8;"#,
                addr * 2
            )
            .unwrap();
            if !query {
                writeln!(
                    code,
                    r#"  sub.rn.f32 %x{i},%x{i},%km;
  cvt.rn.bf16.f32 %h,%x{i};
  {guard}st.global.b16 [%p4+{}],%h;
  mov.b32 %x{i},{{%zero,%h}};"#,
                    addr * 2
                )
                .unwrap();
                // Mask after centering. A zero input would otherwise make
                // the padded row contribute -mean to the shared scale.
                if !guard.is_empty() {
                    writeln!(code, "  @!%valid mov.f32 %x{i},0f00000000;").unwrap();
                }
            }
            writeln!(code, "  abs.f32 %tmp,%x{i};\n  max.f32 %peak,%peak,%tmp;").unwrap();
        }
        writeln!(
            stores,
            r#"
  div.full.f32 %tmp,%x{i},%scale;
  setp.ge.f32 %positive,%tmp,0f00000000;
  selp.f32 %bias,0f3f000000,0fbf000000,%positive;
  add.rn.f32 %tmp,%tmp,%bias;
  cvt.rzi.s32.f32 %r8,%tmp;
  st.global.u8 [%p1+{addr}],%r8;"#
        )
        .unwrap();
    }
    let mean = if query {
        ""
    } else {
        r#"
  mad.lo.u32 %r7,%r2,128,%r1;
  mul.wide.u32 %p6,%r7,2;
  add.u64 %p3,%p3,%p6;
  ld.global.u16 %r8,[%p3];
  shl.b32 %r8,%r8,16;
  mov.b32 %km,%r8;
  mov.b16 %zero,0;
"#
    };
    let reduction=[16,8,4,2,1].map(|delta|format!("  shfl.sync.bfly.b32 %tmp,%peak,{delta},31,0xffffffff;\n  max.f32 %peak,%peak,%tmp;\n")).concat();
    format!(
        r#"
.visible .entry quant_{name}(
  .param .u64 input, .param .u64 output, .param .u64 scales,
  .param .u64 mean, .param .u64 centered, .param .u32 n, .param .u32 pitch
)
.reqntid 128, 1, 1
{{
  .reg .b64 %p<7>;
  .reg .b32 %r<10>,%pitch,%left;
  .reg .b16 %h,%zero;
  .reg .f32 %x<{rows}>,%peak,%tmp,%km,%bias,%scale;
  .reg .pred %first,%leader,%positive,%partial,%valid;
  .shared .align 4 .b32 amax;
  ld.param.u64 %p0,[input];
  ld.param.u64 %p1,[output];
  ld.param.u64 %p2,[scales];
  ld.param.u64 %p3,[mean];
  ld.param.u64 %p4,[centered];
  ld.param.u32 %r0,[n];
  ld.param.u32 %pitch,[pitch];
  mov.u32 %r1,%tid.x;
  mov.u32 %r2,%ctaid.y;
  mov.u32 %r3,%ctaid.x;
  mov.u32 %r4,%nctaid.x;
  mad.lo.u32 %r4,%r2,%r4,%r3;
  mul.wide.u32 %p5,%r4,4;
  add.u64 %p2,%p2,%p5;
  div.u32 %r5,%r3,{groups};
  rem.u32 %r6,%r3,{groups};
  mul.lo.u32 %r6,%r6,{paired};
  mad.lo.u32 %r5,%r5,{tile},%r6;
  // Entire Q groups may lie beyond n. Keep the remaining count signed.
  sub.s32 %left,%r0,%r5;
  mad.lo.u32 %r6,%r2,%pitch,%r5;
  mul.wide.u32 %p5,%r6,128;
  mad.wide.u32 %p5,%r1,1,%p5;
  add.u64 %p1,%p1,%p5;
  mad.lo.u32 %r5,%r2,%r0,%r5;
  mul.wide.u32 %p5,%r5,256;
  mad.wide.u32 %p5,%r1,2,%p5;
  add.u64 %p0,%p0,%p5;
  add.u64 %p4,%p4,%p5;
  setp.eq.u32 %first,%r1,0;
  mov.f32 %peak,0f00000000;
  @%first st.shared.b32 [amax],%peak;
  {mean}
  setp.lt.s32 %partial,%left,{span};
  @%partial bra.uni masked;
  {loads}
  bra.uni reduce;
masked:
  {tail}
reduce:
  {reduction}
  and.b32 %r9,%r1,31;
  setp.eq.u32 %leader,%r9,0;
  bar.sync 0;
  mov.b32 %r9,%peak;
  @%leader atom.shared.max.u32 %r8,[amax],%r9;
  bar.sync 0;
  ld.shared.f32 %peak,[amax];
  fma.rn.f32 %scale,%peak,0f3c010204,0f33d6bf95;
  @%first st.global.f32 [%p2],%scale;
  {stores}
  ret;
}}
"#,
        tile = groups * rows,
        span = (rows / paired - 1) * 8 + paired,
    )
}
