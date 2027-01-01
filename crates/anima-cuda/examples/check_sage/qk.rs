//! SM89 per-thread quantization. The Rust generator specializes the row
//! mapping for Q and K. No CUDA compiler is required at run time.
pub fn ptx() -> String {
    let mut source = String::from(MEAN);
    for query in [true, false] {
        source.push_str(&quant(query));
    }
    source
}

// One thread reduces a column of a head. The mean is rounded to BF16
// before subtraction. Each input word is the original BF16 bit pattern.
const MEAN: &str = r#"
.visible .entry mean_k(.param .u64 input, .param .u64 mean, .param .u32 n) {
  .reg .b64 %p<5>;
  .reg .b32 %r<8>;
  .reg .b16 %h;
  .reg .f32 %f<4>;
  .reg .pred %again;
  ld.param.u64 %p0,[input];
  ld.param.u64 %p1,[mean];
  ld.param.u32 %r0,[n];
  mov.u32 %r1,%ctaid.x;
  mov.u32 %r2,%tid.x;
  mad.lo.u32 %r3,%r1,128,%r2;
  mul.wide.u32 %p2,%r3,2;
  add.u64 %p1,%p1,%p2;
  mul.lo.u32 %r3,%r1,%r0;
  mad.lo.u32 %r3,%r3,128,%r2;
  mul.wide.u32 %p2,%r3,2;
  add.u64 %p0,%p0,%p2;
  mov.f32 %f0,0f00000000;
  mov.u32 %r4,0;
loop:
  ld.global.u16 %r5,[%p0];
  shl.b32 %r5,%r5,16;
  mov.b32 %f1,%r5;
  add.rn.f32 %f0,%f0,%f1;
  add.u64 %p0,%p0,256;
  add.u32 %r4,%r4,1;
  setp.lt.u32 %again,%r4,%r0;
  @%again bra loop;
  cvt.rn.f32.u32 %f2,%r0;
  div.rn.f32 %f3,%f0,%f2;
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
    let mut stores = String::new();
    for i in 0..rows {
        let addr = (i / paired * 8 + i % paired) * 128;
        loads.push_str(&format!(
            r#"
  ld.global.u16 %r8,[%p0+{}];
  shl.b32 %r8,%r8,16;
  mov.b32 %x{i},%r8;
"#,
            addr * 2
        ));
        if !query {
            loads.push_str(&format!(
                r#"
  sub.rn.f32 %x{i},%x{i},%km;
  cvt.rn.bf16.f32 %h,%x{i};
  st.global.b16 [%p4+{}],%h;
  mov.b32 %x{i},{{%zero,%h}};
"#,
                addr * 2
            ));
        }
        loads.push_str(&format!(
            r#"
  abs.f32 %tmp,%x{i};
  max.f32 %peak,%peak,%tmp;
"#
        ));
        stores.push_str(&format!(
            r#"
  div.full.f32 %tmp,%x{i},%scale;
  setp.ge.f32 %positive,%tmp,0f00000000;
  selp.f32 %bias,0f3f000000,0fbf000000,%positive;
  add.rn.f32 %tmp,%tmp,%bias;
  cvt.rzi.s32.f32 %r8,%tmp;
  st.global.u8 [%p1+{addr}],%r8;
"#
        ));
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
  .param .u64 mean, .param .u64 centered, .param .u32 n
) {{
  .reg .b64 %p<7>;
  .reg .b32 %r<10>;
  .reg .b16 %h,%zero;
  .reg .f32 %x<{rows}>,%peak,%tmp,%km,%bias,%scale;
  .reg .pred %first,%leader,%positive;
  .shared .align 4 .b32 amax;
  ld.param.u64 %p0,[input];
  ld.param.u64 %p1,[output];
  ld.param.u64 %p2,[scales];
  ld.param.u64 %p3,[mean];
  ld.param.u64 %p4,[centered];
  ld.param.u32 %r0,[n];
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
  mad.lo.u32 %r5,%r2,%r0,%r5;
  mad.lo.u32 %r5,%r5,128,%r1;
  mul.wide.u32 %p5,%r5,2;
  add.u64 %p0,%p0,%p5;
  add.u64 %p4,%p4,%p5;
  cvt.u64.u32 %p5,%r5;
  add.u64 %p1,%p1,%p5;
  setp.eq.u32 %first,%r1,0;
  mov.f32 %peak,0f00000000;
  @%first st.shared.b32 [amax],%peak;
  {mean}
  {loads}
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
        tile = if query { 32 } else { 64 }
    )
}
