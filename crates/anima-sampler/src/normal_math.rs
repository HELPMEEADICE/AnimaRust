//! Scalar Rust adaptation of the restricted-domain Cephes polynomials in
//! avx_mathfun.h used by ATen normal_fill_16_AVX2. Modified for uniform random
//! inputs only, with separate f32 operations. See licenses/avx_mathfun.txt.
#![allow(clippy::excessive_precision)]

/// Only called for the positive normal interval [2^-24,1].
pub fn log_unit(u: f32) -> f32 {
    let bits = u.to_bits();
    let m = f32::from_bits((bits & 0x7fffff) | 0x3f000000);
    let mut e = (bits >> 23) as f32 - 126.;
    let x = if m < std::f32::consts::FRAC_1_SQRT_2 {
        e -= 1.;
        (m - 1.) + m
    } else {
        m - 1.
    };
    let z = x * x;
    let p = [
        -1.1514610310e-1,
        1.1676998740e-1,
        -1.2420140846e-1,
        1.4249322787e-1,
        -1.6668057665e-1,
        2.0000714765e-1,
        -2.4999993993e-1,
        3.3333331174e-1,
    ]
    .into_iter()
    .fold(7.0376836292e-2f32, |a, b| a * x + b);
    let tail = (p * x * z + e * (-2.12194440e-4)) - 0.5 * z;
    (x + tail) + e * 0.693359375
}

/// One revolution, reduced to [-pi/4, pi/4] before polynomial evaluation.
pub fn sin_cos_unit(u: f32) -> (f32, f32) {
    let angle = u * std::f32::consts::TAU;
    let octant = ((angle * (2. * std::f32::consts::FRAC_2_PI)) as u32 + 1) & !1;
    let j = octant as f32;
    let x = ((angle - j * 0.78515625) - j * 2.4187564849853515625e-4) - j * 3.77489497744594108e-8;
    let z = x * x;
    let c = ((2.443315711809948e-5 * z - 1.388731625493765e-3) * z + 4.166664568298827e-2) * z * z
        - 0.5 * z
        + 1.;
    let s = ((-1.9515295891e-4 * z + 8.3321608736e-3) * z - 1.6666654611e-1) * z * x + x;
    match (octant / 2) & 3 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}
