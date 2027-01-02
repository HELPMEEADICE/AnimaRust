//! SM89 per-thread quantization. The Rust generator specializes the row
//! mapping for Q and K. No CUDA compiler is required at run time.
//! BF16 input and centered K use n rows per head (1..32768). INT8 output
//! uses pitch rows, rounded up to 128 for Q or 64 for K. Launch 128 threads
//! per scale, with grid (pitch / 4 or pitch / 16, batch * heads, 1).
use std::fmt::Write;

pub fn ptx() -> String {
    let mut source = String::from(MEAN);
    source.push_str(&mean_1024());
    source.push_str(&long_mean());
    source.push_str(&quant("q", true, false));
    source.push_str(&quant("k", false, false));
    source.push_str(&quant("k_trace", false, true));
    source
}

#[test]
fn only_diagnostic_k_stores_centered_values() {
    // The two production launches pass a null centered-K address. Both
    // the aligned and predicated paths must leave that address untouched.
    let ptx = ptx();
    let kernel = |name: &str| {
        ptx.split_once(&format!(".visible .entry quant_{name}("))
            .unwrap()
            .1
            .split_once("\n}")
            .unwrap()
            .0
    };
    let trace = kernel("k_trace");
    let store = "st.global.b16 [%p4+";
    assert_eq!(trace.matches(store).count(), 32);
    assert_eq!(trace.matches("@%valid st.global.b16 [%p4+").count(), 16);
    for name in ["q", "k"] {
        assert!(!kernel(name).contains("[%p4"));
    }
    assert!(!kernel("q").contains("[%p3"));
    assert!(
        kernel("k")
            .lines()
            .eq(trace.lines().filter(|line| !line.contains(store)))
    );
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
  // Merge four accumulators per logical warp. Then combine four
  // logical warps in the same binary order as the separate Torch CTA.
  mov.u32 %r7,0;
merge:
  ld.shared.f32 %f0,[%r12];
  ld.shared.f32 %f1,[%r12+512];
  ld.shared.f32 %f2,[%r12+1024];
  ld.shared.f32 %f3,[%r12+1536];
  add.rn.f32 %f0,%f0,%f1;
  add.rn.f32 %f0,%f0,%f2;
  add.rn.f32 %f0,%f0,%f3;
  st.shared.f32 [%r12],%f0;
  add.u32 %r12,%r12,128;
  add.u32 %r7,%r7,1;
  setp.lt.u32 %again,%r7,4;
  @%again bra merge;
  sub.u32 %r12,%r12,512;
  ld.shared.f32 %f0,[%r12];
  ld.shared.f32 %f1,[%r12+128];
  ld.shared.f32 %f2,[%r12+256];
  ld.shared.f32 %f3,[%r12+384];
  add.rn.f32 %f0,%f0,%f2;
  add.rn.f32 %f1,%f1,%f3;
  add.rn.f32 %f0,%f0,%f1;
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

// Torch vectorizes four channels. For 1024 tokens on the observed SM89,
// 128 threads split the sequence over four warps and 16 CTAs. Reproduce
// this tree *inside* one CTA per 32 channels. Warp w owns every 16th row,
// grouped by virtual CTA g=w/4 and y=w%4. The four virtual CTAs g+4*d
// are merged only after the per-CTA tree (0+2)+(1+3).
fn mean_1024() -> String {
    let mut s = String::from(
        r#"
.visible .entry mean_k_1024(.param .u64 input, .param .u64 mean, .param .u32 n)
.reqntid 512, 1, 1
{
  .reg .b64 %base,%dst;
  .reg .u32 %t,%lane,%warp,%chunk,%i,%at,%addr,%tmp;
  .reg .b16 %h;
  .reg .f32 %v<16>,%a<4>,%sum,%b,%c,%d;
  .reg .pred %end;
  .shared .align 4 .f32 partial[2048];
  ld.param.u64 %base,[input];
  ld.param.u64 %dst,[mean];
  mov.u32 %t,%tid.x;
  mov.u32 %chunk,%ctaid.x;
  and.b32 %lane,%t,31;
  shr.u32 %warp,%t,5;
  mad.lo.u32 %i,%chunk,32,%lane;
  mad.wide.u32 %dst,%i,2,%dst;
  and.b32 %i,%i,127;
  shr.u32 %chunk,%chunk,2;
  mad.lo.u32 %chunk,%chunk,1024,%warp;
  mad.lo.u32 %i,%chunk,128,%i;
  mad.wide.u32 %base,%i,2,%base;
  mov.u32 %at,partial;
  mad.lo.u32 %at,%t,4,%at;
"#,
    );
    for d in 0..4 {
        for j in 0..4 {
            for i in 0..4 {
                let idx = i * 4 + j;
                let offset = (16 * d + 64 * i + 256 * j) * 256;
                writeln!(s,"  ld.global.u16 %tmp,[%base+{offset}];\n  shl.b32 %tmp,%tmp,16;\n  mov.b32 %v{idx},%tmp;").unwrap();
            }
        }
        for i in 0..4 {
            let start = i * 4;
            writeln!(s, "  mov.f32 %a{i},%v{start};").unwrap();
            for j in 1..4 {
                writeln!(s, "  add.rn.f32 %a{i},%a{i},%v{};", start + j).unwrap();
            }
        }
        writeln!(s,"  add.rn.f32 %sum,%a0,%a1;\n  add.rn.f32 %sum,%sum,%a2;\n  add.rn.f32 %sum,%sum,%a3;\n  st.shared.f32 [%at+{}],%sum;",d*2048).unwrap();
    }
    s.push_str("  bar.sync 0;\n  setp.ge.u32 %end,%warp,4;\n  @%end bra skip;\n  mad.lo.u32 %addr,%warp,128,%lane;\n  mov.u32 %i,partial;\n  mad.lo.u32 %addr,%addr,4,%i;\n");
    for i in 0..4 {
        writeln!(
            s,
            r#"  ld.shared.f32 %a{i},[%addr+{}];
  ld.shared.f32 %b,[%addr+{}];
  ld.shared.f32 %c,[%addr+{}];
  ld.shared.f32 %d,[%addr+{}];
  add.rn.f32 %a{i},%a{i},%c;
  add.rn.f32 %b,%b,%d;
  add.rn.f32 %a{i},%a{i},%b;"#,
            i * 2048,
            i * 2048 + 128,
            i * 2048 + 256,
            i * 2048 + 384
        )
        .unwrap();
    }
    s.push_str(
        r#"
  add.rn.f32 %sum,%a0,%a1;
  add.rn.f32 %sum,%sum,%a2;
  add.rn.f32 %sum,%sum,%a3;
skip:
  bar.sync 0;
  @!%end st.shared.f32 [%at],%sum;
  bar.sync 0;
  setp.ne.u32 %end,%warp,0;
  @%end ret;
  ld.shared.f32 %b,[%at+128];
  ld.shared.f32 %c,[%at+256];
  ld.shared.f32 %d,[%at+384];
  add.rn.f32 %sum,%sum,%c;
  add.rn.f32 %b,%b,%d;
  add.rn.f32 %sum,%sum,%b;
  mul.rn.f32 %sum,%sum,0f3a800000;
  cvt.rn.bf16.f32 %h,%sum;
  st.global.b16 [%dst],%h;
  ret;
}
"#,
    );
    s
}

// For B=2 and 16 heads, Torch on the measured 80-SM Ada has 32 output
// tiles and a target grid of 960 blocks. At 2304, 3952 or 4096 keys it
// therefore uses 30 CTAs per output, each with four warps. Reproduce
// those partial sums in one CTA per 32 channels. The dispatcher limits
// the tree to these three lengths and two CFG branches.
fn long_mean() -> String {
    let mut s = String::from(
        r#"
.visible .entry mean_k_30(.param .u64 input, .param .u64 mean, .param .u32 n)
.reqntid 512, 1, 1
{
  .reg .b64 %base,%dst,%src;
  .reg .u32 %n,%t,%lane,%warp,%chunk,%i,%at,%addr,%row,%tmp<4>,%start;
  .reg .b16 %h;
  .reg .f32 %a<4>,%sum,%v,%scale;
  .reg .pred %end,%valid<4>;
  .shared .align 4 .f32 partial[4096];
  ld.param.u64 %base,[input];
  ld.param.u64 %dst,[mean];
  ld.param.u32 %n,[n];
  mov.u32 %t,%tid.x;
  mov.u32 %chunk,%ctaid.x;
  and.b32 %lane,%t,31;
  shr.u32 %warp,%t,5;
  mad.lo.u32 %i,%chunk,32,%lane;
  mad.wide.u32 %dst,%i,2,%dst;
  and.b32 %i,%i,127;
  shr.u32 %chunk,%chunk,2;
  mul.lo.u32 %chunk,%chunk,%n;
  mad.lo.u32 %i,%chunk,128,%i;
  mad.wide.u32 %base,%i,2,%base;
  mov.u32 %at,partial;
  mad.lo.u32 %at,%t,4,%at;
  mov.u32 %addr,%at;
  mov.u32 %start,%warp;
stripe:
  mov.f32 %a0,0f00000000;
  mov.f32 %a1,0f00000000;
  mov.f32 %a2,0f00000000;
  mov.f32 %a3,0f00000000;
  // The last eight warps in stripe seven are padding, not extra CTAs.
  setp.ge.u32 %end,%start,120;
  @%end bra save;
  mov.u32 %row,%start;
  mad.wide.u32 %src,%row,256,%base;
consume:
  sub.u32 %i,%n,%row;
"#,
    );
    // Each virtual warp has four independent accumulators. No predicated
    // load reads beyond the real last token, even in the 3952-row case.
    for i in 0..4 {
        writeln!(s, "  setp.gt.u32 %valid{i},%i,{};\n  mov.u32 %tmp{i},0;\n  @%valid{i} ld.global.u16 %tmp{i},[%src+{}];", i*120,i*120*256).unwrap();
    }
    for i in 0..4 {
        writeln!(
            s,
            "  shl.b32 %tmp{i},%tmp{i},16;\n  mov.b32 %v,%tmp{i};\n  add.rn.f32 %a{i},%a{i},%v;"
        )
        .unwrap();
    }
    s.push_str(
        r#"
  add.u32 %row,%row,480;
  add.u64 %src,%src,122880;
  setp.lt.u32 %end,%row,%n;
  @%end bra consume;
save:
  add.rn.f32 %sum,%a0,%a1;
  add.rn.f32 %sum,%sum,%a2;
  add.rn.f32 %sum,%sum,%a3;
  st.shared.f32 [%addr],%sum;
  add.u32 %addr,%addr,2048;
  add.u32 %start,%start,16;
  setp.lt.u32 %end,%start,128;
  @%end bra stripe;
  bar.sync 0;
  setp.ge.u32 %end,%warp,4;
  @%end bra skip;
  mad.lo.u32 %addr,%warp,128,%lane;
  mov.u32 %i,partial;
  mad.lo.u32 %addr,%addr,4,%i;
  mov.f32 %sum,0f00000000;
"#,
    );
    for d in 0..8 {
        for y in 0..4 {
            writeln!(s, "  ld.shared.f32 %a{y},[%addr+{}];", 2048 * d + 128 * y).unwrap();
        }
        s.push_str(
            r#"  add.rn.f32 %a0,%a0,%a2;
  add.rn.f32 %a1,%a1,%a3;
  add.rn.f32 %a0,%a0,%a1;
  add.rn.f32 %sum,%sum,%a0;
"#,
        );
    }
    // Wait for all shared reads before reusing stripe zero for four
    // CTA totals. Warp zero still owns its own sum after the barrier.
    s.push_str(
        r#"skip:
  bar.sync 0;
  @!%end st.shared.f32 [%at],%sum;
  bar.sync 0;
  setp.ne.u32 %end,%warp,0;
  @%end ret;
  ld.shared.f32 %a1,[%at+128];
  ld.shared.f32 %a2,[%at+256];
  ld.shared.f32 %a3,[%at+384];
  add.rn.f32 %sum,%sum,%a2;
  add.rn.f32 %a1,%a1,%a3;
  add.rn.f32 %sum,%sum,%a1;
  cvt.rn.f32.u32 %scale,%n;
  rcp.rn.f32 %scale,%scale;
  mul.rn.f32 %sum,%sum,%scale;
  cvt.rn.bf16.f32 %h,%sum;
  st.global.b16 [%dst],%h;
  ret;
}
"#,
    );
    s
}

fn quant(name: &str, query: bool, save_centered: bool) -> String {
    // Each CTA owns a scale. Q picks every eighth row of a 32-row
    // warp tile. K picks adjacent pairs every eight rows of a 64-row tile.
    let (groups, rows, paired) = if query { (8, 4, 1) } else { (4, 16, 2) };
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
                    "  sub.rn.f32 %x{i},%x{i},%km;\n  cvt.rn.bf16.f32 %h,%x{i};"
                )
                .unwrap();
                if save_centered {
                    writeln!(code, "  {guard}st.global.b16 [%p4+{}],%h;", addr * 2).unwrap();
                }
                writeln!(code, "  mov.b32 %x{i},{{%zero,%h}};").unwrap();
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
