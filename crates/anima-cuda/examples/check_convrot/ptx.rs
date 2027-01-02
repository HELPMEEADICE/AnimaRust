//! SM89 development kernels for fixed, two-branch ConvRot256 projections.
use std::fmt::Write;

pub fn source() -> String {
    let mut s = String::from(
        r#"
.version 8.0
.target sm_89
.address_size 64

.visible .entry rotate(
    .param .u64 input, .param .u64 output, .param .u64 scales, .param .u32 width
)
.reqntid 256,1,1
{
    .reg .u32 %thread,%row,%k,%base,%i,%j,%t,%u,%r,%buf;
    .reg .u64 %x,%q,%sc,%addr;
    .reg .f32 %a,%b,%c,%d,%sum,%v,%max,%scale,%factor;
    .reg .pred %loop,%first,%valid;
    .shared .align 16 .f32 sm[8192];
    .shared .align 4 .u32 peak;
    ld.param.u64 %x,[input];
    ld.param.u64 %q,[output];
    ld.param.u64 %sc,[scales];
    ld.param.u32 %k,[width];
    mov.u32 %thread,%tid.x;
    mov.u32 %row,%ctaid.x;
    mov.u32 %buf,sm;
    mul.lo.u32 %base,%row,%k;
    mad.wide.u32 %x,%base,2,%x;
    mad.wide.u32 %q,%base,1,%q;
    mad.wide.u32 %sc,%row,4,%sc;
    setp.eq.u32 %first,%thread,0;
    mov.u32 %r,0;
    @%first st.shared.u32 [peak],%r;
    mov.u32 %i,%thread;
load:
    mad.wide.u32 %addr,%i,2,%x;
    ld.global.u16 %r,[%addr];
    shl.b32 %r,%r,16;
    mad.lo.u32 %j,%i,4,%buf;
    st.shared.b32 [%j],%r;
    add.u32 %i,%i,256;
    setp.lt.u32 %loop,%i,%k;
    @%loop bra load;
    shr.u32 %u,%k,2;
"#,
    );
    // Four radix-four passes. Each lane updates a disjoint quartet and
    // the next pass only starts once all quartets have been committed.
    for stride in [1u32, 4, 16, 64] {
        let (b, c, d) = (stride * 4, stride * 8, stride * 12);
        let mask = stride - 1;
        writeln!(
            s,
            r#"
    bar.sync 0;
    mov.u32 %i,%thread;
    setp.ge.u32 %valid,%i,%u;
    @%valid bra done{stride};
pass{stride}:
    and.b32 %t,%i,{mask};
    sub.u32 %j,%i,%t;
    mad.lo.u32 %j,%j,4,%t;
    mul.lo.u32 %j,%j,4;
    add.u32 %j,%j,%buf;
    ld.shared.f32 %a,[%j];
    ld.shared.f32 %b,[%j+{b}];
    ld.shared.f32 %c,[%j+{c}];
    ld.shared.f32 %d,[%j+{d}];
    add.rn.f32 %sum,%a,%b;
    add.rn.f32 %sum,%sum,%c;
    add.rn.f32 %sum,%sum,%d;
    fma.rn.f32 %v,%d,0fc0000000,%sum;
    st.shared.f32 [%j],%v;
    fma.rn.f32 %v,%c,0fc0000000,%sum;
    st.shared.f32 [%j+{b}],%v;
    fma.rn.f32 %v,%b,0fc0000000,%sum;
    st.shared.f32 [%j+{c}],%v;
    fma.rn.f32 %v,%a,0fc0000000,%sum;
    st.shared.f32 [%j+{d}],%v;
    add.u32 %i,%i,256;
    setp.lt.u32 %loop,%i,%u;
    @%loop bra pass{stride};
done{stride}:"#
        )
        .unwrap();
    }
    s.push_str(
        r#"
    bar.sync 0;
    mov.f32 %max,0f00000000;
    mov.u32 %i,%thread;
amax:
    mad.lo.u32 %j,%i,4,%buf;
    ld.shared.f32 %v,[%j];
    abs.f32 %v,%v;
    max.f32 %max,%max,%v;
    add.u32 %i,%i,256;
    setp.lt.u32 %loop,%i,%k;
    @%loop bra amax;
    mov.b32 %t,%max;
    redux.sync.max.u32 %r,%t,0xffffffff;
    and.b32 %t,%thread,31;
    setp.eq.u32 %valid,%t,0;
    @%valid atom.shared.max.u32 %t,[peak],%r;
    bar.sync 0;
    ld.shared.f32 %max,[peak];
    mul.rn.f32 %max,%max,0f3d800000;
    div.rn.f32 %scale,%max,0f42fe0000;
    @%first st.global.f32 [%sc],%scale;
    setp.eq.f32 %valid,%max,0f00000000;
    div.rn.f32 %factor,0f42fe0000,%max;
    @%valid mov.f32 %factor,0f00000000;
    mov.u32 %i,%thread;
pack:
    mad.lo.u32 %j,%i,4,%buf;
    ld.shared.f32 %v,[%j];
    mul.rn.f32 %v,%v,0f3d800000;
    mul.rn.f32 %v,%v,%factor;
    cvt.rni.s32.f32 %r,%v;
    mad.wide.u32 %addr,%i,1,%q;
    st.global.u8 [%addr],%r;
    add.u32 %i,%i,256;
    setp.lt.u32 %loop,%i,%k;
    @%loop bra pack;
    ret;
}

.visible .entry two_rows(
    .param .u64 input, .param .u64 weights, .param .u64 output, .param .u32 width
)
.reqntid 32,1,1
{
    .reg .u32 %idx,%k,%lane,%off,%a,%b,%sum,%t;
    .reg .u64 %x,%w,%out;
    .reg .pred %p;
    ld.param.u64 %x,[input];
    ld.param.u64 %w,[weights];
    ld.param.u64 %out,[output];
    ld.param.u32 %k,[width];
    mov.u32 %idx,%ctaid.x;
    mov.u32 %lane,%tid.x;
    mul.lo.u32 %off,%lane,4;
    mad.lo.u32 %t,%idx,%k,%off;
    mad.wide.u32 %w,%t,1,%w;
    mov.u32 %t,%ctaid.y;
    mad.lo.u32 %a,%t,%k,%off;
    mad.wide.u32 %x,%a,1,%x;
    mov.u32 %a,%nctaid.x;
    mad.lo.u32 %idx,%a,%t,%idx;
    mad.wide.u32 %out,%idx,4,%out;
    mov.u32 %sum,0;
dot:
    ld.global.b32 %a,[%x];
    ld.global.b32 %b,[%w];
    dp4a.s32.s32 %sum,%a,%b,%sum;
    add.u64 %x,%x,128;
    add.u64 %w,%w,128;
    add.u32 %off,%off,128;
    setp.lt.u32 %p,%off,%k;
    @%p bra dot;
    redux.sync.add.s32 %t,%sum,0xffffffff;
    setp.eq.u32 %p,%lane,0;
    @%p st.global.u32 [%out],%t;
    ret;
}
"#,
    );
    s
}

pub fn scale_kernels() -> String {
    let mut s = String::new();
    for (name, a, b, c) in [
        ("xw", "acc", "xs", "ws"),
        ("wx", "acc", "ws", "xs"),
        ("scales", "xs", "ws", "acc"),
    ] {
        writeln!(
            s,
            r#"
.visible .entry scale_{name}(
    .param .u64 dots, .param .u64 row_scale, .param .u64 weight_scale,
    .param .u64 output, .param .u32 columns
)
.reqntid 256,1,1
{{
    .reg .u32 %r,%n,%col,%i,%t;
    .reg .u64 %x,%w,%d,%out;
    .reg .f32 %xs,%ws,%acc,%v;
    .reg .b16 %half;
    ld.param.u64 %d,[dots];
    ld.param.u64 %x,[row_scale];
    ld.param.u64 %w,[weight_scale];
    ld.param.u64 %out,[output];
    ld.param.u32 %n,[columns];
    mov.u32 %t,%tid.x;
    mov.u32 %col,%ctaid.x;
    mad.lo.u32 %col,%col,256,%t;
    mov.u32 %r,%ctaid.y;
    mad.lo.u32 %i,%r,%n,%col;
    mad.wide.u32 %x,%r,4,%x;
    mad.wide.u32 %w,%col,4,%w;
    mad.wide.u32 %d,%i,4,%d;
    mad.wide.u32 %out,%i,2,%out;
    ld.global.s32 %t,[%d];
    ld.global.f32 %xs,[%x];
    ld.global.f32 %ws,[%w];
    cvt.rn.f32.s32 %acc,%t;
    mul.rn.f32 %v,%{a},%{b};
    mul.rn.f32 %v,%v,%{c};
    cvt.rn.bf16.f32 %half,%v;
    st.global.b16 [%out],%half;
    ret;
}}
"#
        )
        .unwrap();
    }
    s
}
