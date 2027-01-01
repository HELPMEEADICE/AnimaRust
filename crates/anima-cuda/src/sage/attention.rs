//! One warp owns 16 queries, streaming 64 keys at a time. All offsets in
//! this probe are specialized for the HND captures checked by the caller.
use std::fmt::Write;

fn regs(name: &str, start: usize, n: usize) -> String {
    let list = (start..start + n)
        .map(|i| format!("%{name}{i}"))
        .collect::<Vec<_>>()
        .join(",");
    format!("{{{list}}}")
}

pub fn ptx() -> String {
    variant(false) + &variant(true)
}

fn variant(mask: bool) -> String {
    let mut s = String::from(
        r#"
.visible .entry sage_attention(
    .param .u64 q, .param .u64 k, .param .u64 v,
    .param .u64 qs, .param .u64 ks, .param .u64 vs,
    .param .u64 output, .param .u32 keys, .param .u32 valid_k
)
.reqntid 128, 1, 1
{
    .shared .align 16 .b8 kv[16384];
    .reg .b32 %th,%sk,%sk2,%sv,%dstk,%dstv,%lane,%warp;
    .reg .b64 %q,%k,%v,%qs,%ks,%vs,%out,%ptr,%off,%step;
    .reg .b32 %n,%row,%group,%t,%head,%i,%j,%a<16>,%b<4>,%val<4>,%score<4>,%prob<8>,%result<2>,%pair;
    .reg .b16 %h<2>;
    .reg .f32 %qscale,%kscale,%factor,%x,%y,%tmp,%c,%alpha<2>,%m<2>,%sum<2>,%mx<2>,%p<32>,%z<64>;
    .reg .pred %more,%masked;
    .reg .u32 %valid,%stride;
    ld.param.u64 %q,[q];
    ld.param.u64 %k,[k];
    ld.param.u64 %v,[v];
    ld.param.u64 %qs,[qs];
    ld.param.u64 %ks,[ks];
    ld.param.u64 %vs,[vs];
    ld.param.u64 %out,[output];
    ld.param.u32 %n,[keys];
    ld.param.u32 %valid,[valid_k];
    mov.u32 %stride,%nctaid.x;
    shl.b32 %stride,%stride,2;
    mov.u32 %head,%ctaid.y;
    mov.u32 %row,%ctaid.x;
    mov.u32 %th,%tid.x;
    and.b32 %lane,%th,31;
    shr.u32 %warp,%th,5;
    mad.lo.u32 %row,%row,4,%warp;
    shr.u32 %group,%lane,2;
    and.b32 %t,%lane,3;
    mov.u32 %sk,kv;
    and.b32 %i,%lane,7;
    shr.u32 %j,%lane,3;
    xor.b32 %j,%j,%i;
    mad.lo.u32 %sk,%i,128,%sk;
    mad.lo.u32 %sk,%j,16,%sk;
    xor.b32 %sk2,%sk,64;
    mov.u32 %sv,kv;
    add.u32 %sv,%sv,8192;
    shr.u32 %j,%lane,3;
    mad.lo.u32 %sv,%i,64,%sv;
    shr.u32 %i,%i,1;
    xor.b32 %j,%j,%i;
    mad.lo.u32 %sv,%j,16,%sv;
    mov.u32 %dstk,kv;
    shr.u32 %j,%th,3;
    and.b32 %i,%j,7;
    xor.b32 %i,%th,%i;
    mad.lo.u32 %dstk,%i,16,%dstk;
    mov.u32 %dstv,kv;
    add.u32 %dstv,%dstv,8192;
    and.b32 %i,%j,3;
    xor.b32 %i,%th,%i;
    mad.lo.u32 %dstv,%i,16,%dstv;
    mad.lo.u32 %j,%head,%stride,%row;
    mad.lo.u32 %j,%j,16,%group;
    mad.lo.u32 %j,%j,128,%t;
    mad.lo.u32 %j,%t,3,%j;
    cvt.u64.u32 %off,%j;
    add.u64 %q,%q,%off;
    mad.lo.u32 %j,%head,%stride,%row;
    shr.u32 %j,%j,1;
    mad.lo.u32 %j,%j,8,%group;
    mul.wide.u32 %off,%j,4;
    add.u64 %qs,%qs,%off;
    ld.global.f32 %qscale,[%qs];
    mul.lo.u32 %j,%head,%n;
    mul.lo.u32 %j,%j,128;
    mad.lo.u32 %j,%th,16,%j;
    cvt.u64.u32 %off,%j;
    add.u64 %k,%k,%off;
    mul.lo.u32 %j,%head,%n;
    shr.u32 %j,%j,4;
    add.u32 %j,%j,%t;
    mul.wide.u32 %off,%j,4;
    add.u64 %ks,%ks,%off;
    shr.u32 %j,%th,2;
    mad.lo.u32 %j,%head,128,%j;
    mul.lo.u32 %j,%j,%n;
    and.b32 %i,%th,3;
    mad.lo.u32 %j,%i,16,%j;
    mul.wide.u32 %step,%n,32;
    cvt.u64.u32 %off,%j;
    add.u64 %v,%v,%off;
    mul.lo.u32 %j,%head,128;
    mad.lo.u32 %j,%t,2,%j;
    mul.wide.u32 %off,%j,4;
    add.u64 %vs,%vs,%off;
    mad.lo.u32 %j,%head,%stride,%row;
    mad.lo.u32 %j,%j,16,%group;
    mul.lo.u32 %j,%j,128;
    mad.lo.u32 %j,%t,2,%j;
    mul.wide.u32 %off,%j,2;
    add.u64 %out,%out,%off;
    mov.f32 %m0,0fff800000;
    mov.f32 %m1,0fff800000;
    mov.f32 %sum0,0f00000000;
    mov.f32 %sum1,0f00000000;
    mov.u32 %i,0;
"#,
    );
    if mask {
        s = s.replace(".entry sage_attention(", ".entry sage_attention_tail(");
    }
    for i in 0..64 {
        writeln!(s, "    mov.f32 %z{i},0f00000000;").unwrap();
    }
    // A fragments consist of two rows and two 16-byte channel groups.
    for j in 0..16 {
        let offset = j / 4 * 32 + (j % 2) * 8 * 128 + (j / 2 % 2) * 16;
        writeln!(s, "    ld.global.u32 %a{j},[%q+{offset}];").unwrap();
    }
    // Four warps reuse the key and value tile. Store 16-byte vectors
    // with row-dependent XOR offsets so ldmatrix loads occupy distinct
    // banks. The last barrier in the loop guards tile reuse.
    s.push_str(
        r#"
tile:
    cp.async.cg.shared.global [%dstk],[%k],16;
    cp.async.cg.shared.global [%dstk+2048],[%k+2048],16;
    cp.async.cg.shared.global [%dstk+4096],[%k+4096],16;
    cp.async.cg.shared.global [%dstk+6144],[%k+6144],16;
    cp.async.commit_group;
    mov.u64 %ptr,%v;
    cp.async.cg.shared.global [%dstv],[%ptr],16;
    add.u64 %ptr,%ptr,%step;
    cp.async.cg.shared.global [%dstv+2048],[%ptr],16;
    add.u64 %ptr,%ptr,%step;
    cp.async.cg.shared.global [%dstv+4096],[%ptr],16;
    add.u64 %ptr,%ptr,%step;
    cp.async.cg.shared.global [%dstv+6144],[%ptr],16;
    cp.async.commit_group;
    ld.global.f32 %kscale,[%ks];
    mul.rn.f32 %factor,%qscale,%kscale;
    cp.async.wait_group 1;
    bar.sync 0;
"#,
    );
    // SM89 fuses the log2 scale with the Q/K scales except for the
    // final two tiles. Their FP32 rounding points are observable in BF16.
    let sm = (128f32.sqrt().recip() * std::f32::consts::LOG2_E).to_bits();
    writeln!(
        s,
        r#"
    add.u32 %j,%i,128;
    setp.lt.u32 %more,%j,%n;
    mov.f32 %c,0f{sm:08x};
    @%more mul.rn.f32 %c,%factor,%c;"#
    )
    .unwrap();
    if mask {
        s.push_str("    mad.lo.u32 %lane,%t,2,%i;\n");
    }
    let score = regs("score", 0, 4);
    for tile in 0..8 {
        for d in 0..4 {
            let a = regs("a", 4 * d, 4);
            let c = if d == 0 { "{0,0,0,0}" } else { &score };
            if d % 2 == 0 {
                let addr = if d == 0 { "sk" } else { "sk2" };
                writeln!(s,"    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%b0,%b1,%b2,%b3}},[%{addr}+{}];",tile*1024).unwrap();
            }
            let b = regs("b", d % 2 * 2, 2);
            writeln!(
                s,
                "    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {score},{a},{b},{c};"
            )
            .unwrap();
        }
        for d in 0..4 {
            let p = tile * 4 + d;
            writeln!(
                s,
                "    cvt.rn.f32.s32 %p{p},%score{d};\n    @!%more mul.rn.f32 %p{p},%p{p},%factor;"
            )
            .unwrap();
            if mask {
                // Mask synthetic storage padding only. All real conditioning
                // rows (including model-supplied zero keys) enter softmax.
                writeln!(s, "    add.u32 %j,%lane,{};\n    setp.ge.u32 %masked,%j,%valid;\n    @%masked mov.f32 %p{p},0fff800000;", tile*8+d%2).unwrap();
            }
        }
    }
    let offset = (-8.807f32).to_bits();
    // Subgroups of four lanes own one row in each half of the fragment.
    for r in 0..2 {
        writeln!(s, "    mov.f32 %mx{r},0fff800000;").unwrap();
        let row = (0..16).map(|j| j / 2 * 4 + 2 * r + j % 2);
        for p in row.clone() {
            writeln!(s, "    max.f32 %mx{r},%mx{r},%p{p};").unwrap();
        }
        writeln!(s, "    fma.rn.ftz.f32 %mx{r},%mx{r},%c,0f{offset:08x};").unwrap();
        for d in [1, 2] {
            writeln!(s,"    shfl.sync.bfly.b32 %tmp,%mx{r},{d},31,0xffffffff;\n    max.f32 %mx{r},%mx{r},%tmp;").unwrap();
        }
        writeln!(
            s,
            r#"
    max.f32 %mx{r},%mx{r},%m{r};
    sub.rn.f32 %tmp,%m{r},%mx{r};
    ex2.approx.ftz.f32 %alpha{r},%tmp;
    mov.f32 %m{r},%mx{r};
    neg.f32 %tmp,%mx{r};"#
        )
        .unwrap();
        for p in row {
            writeln!(
                s,
                "    fma.rn.ftz.f32 %p{p},%p{p},%c,%tmp;\n    ex2.approx.ftz.f32 %p{p},%p{p};"
            )
            .unwrap();
        }
        // Each lane retains its own denominator through the full K loop.
        // Add each group of four before folding it into the previous tile.
        for j in 0..4 {
            let p = j * 8 + 2 * r;
            writeln!(s,"    add.rn.f32 %x,%p{p},%p{};\n    add.rn.f32 %x,%x,%p{};\n    add.rn.f32 %x,%x,%p{};",p+1,p+4,p+5).unwrap();
            if j == 0 {
                writeln!(s, "    fma.rn.f32 %sum{r},%sum{r},%alpha{r},%x;").unwrap();
            } else {
                writeln!(s, "    add.rn.f32 %sum{r},%sum{r},%x;").unwrap();
            }
        }
    }

    // Pack 0/1,8/9 then 2/3,10/11 across lanes. V was transposed and
    // permuted into the same sequence order during quantization.
    for j in 0..8 {
        let a = j / 2 * 8 + j % 2 * 2;
        writeln!(
            s,
            r#"
    cvt.rn.satfinite.e4m3x2.f32 %h0,%p{},%p{a};
    cvt.rn.satfinite.e4m3x2.f32 %h1,%p{},%p{};
    mov.b32 %prob{j},{{%h0,%h1}};"#,
            a + 1,
            a + 5,
            a + 4
        )
        .unwrap();
    }
    s.push_str("    cp.async.wait_group 0;\n    bar.sync 0;\n");
    for d in 0..16 {
        for j in 0..2 {
            let a = regs("prob", 4 * j, 4);
            if j == 0 {
                s.push_str("    mov.b32 %result0,0;\n    mov.b32 %result1,0;\n");
            }
            let c = "{%result0,%result1}";
            if j == 0 {
                writeln!(s,"    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%val0,%val1,%val2,%val3}},[%sv+{}];",d*512).unwrap();
            }
            let val = regs("val", j * 2, 2);
            writeln!(s,"    mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {{%result0,%result1}},{a},{val},{c};").unwrap();
        }
        for r in 0..2 {
            writeln!(s, "    mov.b32 {{%h0,%h1}},%result{r};").unwrap();
            for j in 0..2 {
                let z = d * 4 + 2 * r + j;
                writeln!(
                    s,
                    "    cvt.f32.f16 %tmp,%h{j};\n    fma.rn.f32 %z{z},%z{z},%alpha{r},%tmp;"
                )
                .unwrap();
            }
        }
    }
    s.push_str(
        r#"
    bar.sync 0;
    add.u32 %i,%i,64;
    add.u64 %k,%k,8192;
    add.u64 %v,%v,64;
    add.u64 %ks,%ks,16;
    setp.lt.u32 %more,%i,%n;
    @%more bra tile;
"#,
    );
    for r in 0..2 {
        for d in [1, 2] {
            writeln!(s,"    shfl.sync.bfly.b32 %tmp,%sum{r},{d},31,0xffffffff;\n    add.rn.f32 %sum{r},%sum{r},%tmp;").unwrap();
        }
        writeln!(s, "    rcp.approx.ftz.f32 %sum{r},%sum{r};").unwrap();
    }
    for d in 0..16 {
        writeln!(s, "    ld.global.v2.f32 {{%x,%y}},[%vs+{}];", d * 32).unwrap();
        for r in 0..2 {
            let a = d * 4 + 2 * r;
            for (j, scale) in ["x", "y"].iter().enumerate() {
                let z = a + j;
                writeln!(
                    s,
                    "    mul.rn.f32 %z{z},%z{z},%sum{r};\n    mul.rn.f32 %z{z},%z{z},%{scale};"
                )
                .unwrap();
            }
            writeln!(
                s,
                "    cvt.rn.bf16x2.f32 %pair,%z{},%z{a};\n    st.global.b32 [%out+{}],%pair;",
                a + 1,
                (r * 8 * 128 + d * 8) * 2
            )
            .unwrap();
        }
    }
    s.push_str("    ret;\n}\n");
    s
}
