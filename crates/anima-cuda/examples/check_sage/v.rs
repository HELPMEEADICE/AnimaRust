//! Per-channel V quantization for the SM89 SageAttention probe.
//! Launch (128, 16, B) blocks of (256, 1, 1) threads. Input is contiguous
//! BF16 [B,16,N,128], output E4M3FN [B,16,128,round_up(N,64)] and scales
//! FP32 [B,16,128]. The caller checks finite inputs, 0 < N <= i32::MAX-63,
//! disjoint buffers, two-byte alignment for V/output and four for scales.
pub fn ptx() -> String {
    r#"
.visible .entry sage_v_bf16(
    .param .u64 v,
    .param .u64 out,
    .param .u64 scales,
    .param .u32 n,
    .param .f32 scale_max
)
.reqntid 256, 1, 1
{
    .shared .align 4 .u32 warp_peaks[8];
    .reg .pred %p;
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
    mov.u32 %sm, warp_peaks;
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
"#
    .to_owned()
}
