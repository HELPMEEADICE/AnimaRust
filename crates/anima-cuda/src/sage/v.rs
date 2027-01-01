//! SM89 V transpose, per-channel scaling and E4M3 conversion.
//! For sage_v_bf16, one CTA owns eight adjacent channels and one head. The 128/256 threads
//! each cover a permuted packet of four tokens when N is 512/1024.
//! sage_v_wide uses the same layout for N=2304/3952/4096. Launch one
//! thread per four padded tokens (18/31/32 full warps respectively).
//! Both vector entries require 16-byte input and 4-byte output alignment.
//!
//! sage_v_tail accepts any positive N up to i32::MAX-63 with the same ABI.
//! Launch (128, 16, B) blocks of (256, 1, 1). Each block reads one channel
//! of finite BF16 [B,16,N,128], writes E4M3 [B,16,128,round_up(N,64)] and
//! one FP32 scale in [B,16,128]. Use disjoint buffers aligned to 2/2/4 bytes.
use std::fmt::Write;

pub fn ptx() -> String {
    let mut s = String::new();
    vector(&mut s, false);
    vector(&mut s, true);
    s.push_str(TAIL);
    s
}

fn vector(s: &mut String, wide: bool) {
    let (name, stride) = if wide {
        ("sage_v_wide", 128)
    } else {
        ("sage_v_bf16", 32)
    };
    writeln!(s, "\n.visible .entry {name}(").unwrap();
    s.push_str(
        r#"
    .param .u64 v, .param .u64 out, .param .u64 scales,
    .param .u32 n, .param .f32 scale_max
)
"#,
    );
    if wide {
        s.push_str(".maxntid 1024, 1, 1\n");
    }
    writeln!(
        s,
        "{{\n    .shared .align 4 .u32 warp_peaks[{}];",
        stride * 8 / 4
    )
    .unwrap();
    s.push_str(
        r#"
    .reg .pred %p, %zero;
    .reg .b16 %pair<2>;
    .reg .u32 %b,%h,%d,%bh,%channel,%thread,%n,%warp,%sm,%addr,%pitch;
    .reg .u32 %a,%r,%j,%source,%maximum,%pack,%v<16>,%u<4>;
    .reg .u64 %input,%output,%scale,%ptr,%step;
    .reg .f32 %amax,%limit,%factor,%inv,%lo,%hi;
    ld.param.u64 %input,[v];
    ld.param.u64 %output,[out];
    ld.param.u64 %scale,[scales];
    ld.param.u32 %n,[n];
    ld.param.f32 %limit,[scale_max];
    mov.u32 %thread,%tid.x;
    mov.u32 %d,%ctaid.x;
    mov.u32 %h,%ctaid.y;
    mov.u32 %b,%ctaid.z;
    mad.lo.u32 %bh,%b,16,%h;
    mul.lo.u32 %d,%d,8;
    mad.lo.u32 %channel,%bh,128,%d;
"#,
    );
    let pitch = if wide {
        s.push_str("    mov.u32 %pitch,%ntid.x;\n    shl.b32 %pitch,%pitch,2;\n");
        "%pitch"
    } else {
        "%n"
    };
    writeln!(s, "    mad.wide.u32 %output,%channel,{pitch},%output;").unwrap();
    s.push_str(
        "    mad.wide.u32 %scale,%channel,4,%scale;\n    mad.wide.u32 %output,%thread,4,%output;\n",
    );
    writeln!(s, "    cvt.u64.u32 %step,{pitch};").unwrap();
    s.push_str(
        r#"

    // Destination packet 4*t holds rows 16*(t/4)+2*(t%4)+{0,1,8,9}.
    and.b32 %j,%thread,3;
    and.b32 %source,%thread,0xfffffffc;
    shl.b32 %source,%source,2;
    mad.lo.u32 %source,%j,2,%source;
"#,
    );
    if wide {
        // The caller selects only whole 16-token packets. The final
        // packet at 3952 is padding in every channel. Skip all four
        // loads, but join the warp reductions and the block barrier.
        s.push_str("    setp.ge.u32 %p,%source,%n;\n    @%p bra V_WIDE_PAD;\n");
    }
    s.push_str(
        r#"
    mad.lo.u32 %r,%bh,%n,%source;
    mad.lo.u32 %r,%r,128,%d;
    mad.wide.u32 %ptr,%r,2,%input;
    ld.global.v4.b32 {%v0,%v1,%v2,%v3},[%ptr];
    ld.global.v4.b32 {%v4,%v5,%v6,%v7},[%ptr+256];
    ld.global.v4.b32 {%v8,%v9,%v10,%v11},[%ptr+2048];
    ld.global.v4.b32 {%v12,%v13,%v14,%v15},[%ptr+2304];
"#,
    );
    if wide {
        s.push_str("    bra V_WIDE_JOIN;\nV_WIDE_PAD:\n");
        for i in 0..16 {
            writeln!(s, "    mov.u32 %v{i},0;").unwrap();
        }
        s.push_str("V_WIDE_JOIN:\n");
    }
    s.push_str(
        r#"

    mov.u32 %sm,warp_peaks;
    shr.u32 %warp,%thread,5;
    mad.lo.u32 %addr,%warp,4,%sm;
    and.b32 %a,%thread,31;
    setp.eq.u32 %p,%a,0;
"#,
    );
    for d in 0..8 {
        for j in 0..4 {
            let r = j * 4 + d / 2;
            if d % 2 == 0 {
                writeln!(s, "    and.b32 %a,%v{r},0x7fff;").unwrap();
            } else {
                writeln!(s, "    bfe.u32 %a,%v{r},16,15;").unwrap();
            }
            let prev = if j == 0 { "0" } else { "%maximum" };
            writeln!(s, "    max.u32 %maximum,{prev},%a;").unwrap();
        }
        writeln!(s,"    redux.sync.max.u32 %maximum,%maximum,0xffffffff;\n    @%p st.shared.u32 [%addr+{}],%maximum;",d*stride).unwrap();
    }
    s.push_str("    bar.sync 0;\n");
    if wide {
        // Every warp reads all valid partials. Spare
        // lanes duplicate slot zero (max is idempotent). A mask would
        // miss valid slots for non-power-of-two warp counts.
        s.push_str(
            r#"
    mov.u32 %warp,%ntid.x;
    shr.u32 %warp,%warp,5;
    and.b32 %a,%thread,31;
    setp.lt.u32 %p,%a,%warp;
    selp.u32 %a,%a,0,%p;
"#,
        );
    } else {
        s.push_str(
            r#"
    shr.u32 %a,%n,7;
    sub.u32 %a,%a,1;
    and.b32 %a,%a,%thread;
"#,
        );
    }
    s.push_str(
        r#"
    mad.lo.u32 %addr,%a,4,%sm;
    setp.eq.u32 %p,%thread,0;
    rcp.approx.ftz.f32 %inv,%limit;
"#,
    );
    for d in 0..8 {
        // The two reciprocal operations are independent. Inverting an
        // already-rounded output scale would change several FP8 ties.
        writeln!(
            s,
            r#"
    ld.shared.u32 %a,[%addr+{}];
    redux.sync.max.u32 %maximum,%a,0xffffffff;
    shl.b32 %a,%maximum,16;
    mov.b32 %amax,%a;
    mul.rn.ftz.f32 %lo,%amax,%inv;
    @%p st.global.f32 [%scale+{}],%lo;
    rcp.approx.ftz.f32 %factor,%amax;
    mul.rn.ftz.f32 %factor,%factor,%limit;
    // A zero output scale (including values flushed to zero) cannot
    // represent any contribution. Avoid zero times infinity before E4M3.
    setp.eq.ftz.f32 %zero, %lo, 0f00000000;
    @%zero mov.f32 %factor, 0f00000000;"#,
            d * stride,
            d * 4
        )
        .unwrap();
        for j in 0..4 {
            let r = j * 4 + d / 2;
            if d % 2 == 0 {
                writeln!(s, "    shl.b32 %u{j},%v{r},16;").unwrap();
            } else {
                writeln!(s, "    and.b32 %u{j},%v{r},0xffff0000;").unwrap();
            }
        }
        for j in 0..2 {
            writeln!(
                s,
                r#"
    mov.b32 %lo,%u{};
    mov.b32 %hi,%u{};
    mul.rn.ftz.f32 %lo,%lo,%factor;
    mul.rn.ftz.f32 %hi,%hi,%factor;
    cvt.rn.satfinite.e4m3x2.f32 %pair{j},%hi,%lo;"#,
                j * 2,
                j * 2 + 1
            )
            .unwrap();
        }
        s.push_str("    mov.b32 %pack,{%pair0,%pair1};\n    st.global.b32 [%output],%pack;\n    add.u64 %output,%output,%step;\n");
    }
    s.push_str("    ret;\n}\n");
}

const TAIL: &str = r#"
.visible .entry sage_v_tail(
    .param .u64 v,
    .param .u64 out,
    .param .u64 scales,
    .param .u32 n,
    .param .f32 scale_max
)
.reqntid 256, 1, 1
{
    .shared .align 4 .u32 tail_peaks[8];
    .reg .pred %p, %zero;
    .reg .b16 %pair;
    .reg .u32 %b, %h, %d, %bh, %channel, %thread, %n, %padded;
    .reg .u32 %s, %j, %a, %z, %maximum, %sm, %addr;
    .reg .u64 %input, %output, %scale, %ptr;
    .reg .f32 %amax, %limit, %factor, %lo, %hi;

    ld.param.u64 %input, [v];
    ld.param.u64 %output, [out];
    ld.param.u64 %scale, [scales];
    ld.param.u32 %n, [n];
    ld.param.f32 %limit, [scale_max];
    mov.u32 %thread, %tid.x;
    mov.u32 %d, %ctaid.x;
    mov.u32 %h, %ctaid.y;
    mov.u32 %b, %ctaid.z;
    mad.lo.u32 %bh, %b, 16, %h;
    mad.lo.u32 %channel, %bh, 128, %d;
    add.u32 %padded, %n, 63;
    and.b32 %padded, %padded, 0xffffffc0;

    // Byte offsets use wide arithmetic, even when a batch exceeds 4 GiB.
    mul.wide.u32 %ptr, %bh, %n;
    shl.b64 %ptr, %ptr, 8;
    add.u64 %input, %input, %ptr;
    mad.wide.u32 %input, %d, 2, %input;
    mad.wide.u32 %output, %channel, %padded, %output;
    mad.wide.u32 %scale, %channel, 4, %scale;

    // Unsigned magnitude bits preserve the ordering of finite BF16.
    mov.u32 %maximum, 0;
    mov.u32 %s, %thread;
V_SCAN:
    setp.ge.u32 %p, %s, %n;
    @%p bra V_MERGE;
    mad.wide.u32 %ptr, %s, 256, %input;
    ld.global.u16 %a, [%ptr];
    and.b32 %a, %a, 0x7fff;
    max.u32 %maximum, %maximum, %a;
    add.u32 %s, %s, 256;
    bra V_SCAN;

V_MERGE:
    redux.sync.max.u32 %maximum, %maximum, 0xffffffff;
    mov.u32 %sm, tail_peaks;
    shr.u32 %a, %thread, 5;
    mad.lo.u32 %addr, %a, 4, %sm;
    and.b32 %a, %thread, 31;
    setp.eq.u32 %p, %a, 0;
    @%p st.shared.u32 [%addr], %maximum;
    bar.sync 0;
    // Broadcast all eight partials to every warp, four copies per warp.
    and.b32 %a, %thread, 7;
    mad.lo.u32 %addr, %a, 4, %sm;
    ld.shared.u32 %a, [%addr];
    redux.sync.max.u32 %maximum, %a, 0xffffffff;
    shl.b32 %a, %maximum, 16;
    mov.b32 %amax, %a;

    // SM89 uses separate approximate reciprocals. Inverting the rounded
    // output scale can change which side of an FP8 tie a product lands on.
    rcp.approx.ftz.f32 %lo, %limit;
    mul.rn.ftz.f32 %lo, %amax, %lo;
    setp.eq.u32 %p, %thread, 0;
    @%p st.global.f32 [%scale], %lo;
    rcp.approx.ftz.f32 %factor, %amax;
    mul.rn.ftz.f32 %factor, %factor, %limit;
    // A zero output scale (including values flushed to zero) cannot
    // represent any contribution. Avoid zero times infinity before E4M3.
    setp.eq.ftz.f32 %zero, %lo, 0f00000000;
    @%zero mov.f32 %factor, 0f00000000;

    // A thread writes one pair. Interleave pairs from each half of a
    // 16-token packet, padding the final packet with zero-valued inputs.
    shl.b32 %j, %thread, 1;
V_PACK:
    setp.ge.u32 %p, %j, %padded;
    @%p ret;
    and.b32 %a, %j, 2;
    shl.b32 %a, %a, 2;
    and.b32 %z, %j, 12;
    shr.u32 %z, %z, 1;
    and.b32 %s, %j, 0xfffffff0;
    or.b32 %s, %s, %a;
    or.b32 %s, %s, %z;
    mad.wide.u32 %ptr, %s, 256, %input;
    mov.u32 %a, 0;
    mov.u32 %z, 0;
    setp.lt.u32 %p, %s, %n;
    @%p ld.global.u16 %a, [%ptr];
    add.u32 %s, %s, 1;
    setp.lt.u32 %p, %s, %n;
    @%p ld.global.u16 %z, [%ptr+256];
    shl.b32 %a, %a, 16;
    shl.b32 %z, %z, 16;
    mov.b32 %lo, %a;
    mov.b32 %hi, %z;
    mul.rn.ftz.f32 %lo, %lo, %factor;
    mul.rn.ftz.f32 %hi, %hi, %factor;
    cvt.rn.satfinite.e4m3x2.f32 %pair, %hi, %lo;
    cvt.u64.u32 %ptr, %j;
    add.u64 %ptr, %output, %ptr;
    st.global.u16 [%ptr], %pair;
    add.u32 %j, %j, 512;
    bra V_PACK;
}
"#;
