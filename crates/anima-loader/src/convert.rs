//! Convert BF16 weights to IEEE half without materializing a FP32 matrix.
use half::{bf16, f16};

pub(super) fn bf16_to_f16(src: &[u8], dst: &mut Vec<f16>) {
    let words = src.as_chunks::<2>().0;
    dst.clear();
    dst.reserve(words.len());
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") {
        // SAFETY: AVX2 and F16C are available to this process. The helper
        // uses unaligned loads and checks buffer sizes internally.
        unsafe {
            vectorized(words, dst);
        }
    }
    let tail = &words[dst.len()..];
    dst.extend(
        tail.iter()
            .map(|&x| f16::from_f32(bf16::from_le_bytes(x).to_f32())),
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn vectorized(src: &[[u8; 2]], dst: &mut Vec<f16>) {
    use std::arch::x86_64::*;
    let end = src.len() / 8 * 8;
    assert!(dst.is_empty() && dst.capacity() >= end);
    // SAFETY: end is rounded down to 8 elements. Each load/store accesses
    // exactly 16 bytes inside disjoint source and reserved output buffers.
    // All f16 bit patterns are valid. No uninitialized values become visible.
    unsafe {
        for i in (0..end).step_by(8) {
            let packed = _mm_loadu_si128(src.as_ptr().add(i).cast());
            let bits = _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(packed));
            let values = _mm256_castsi256_ps(bits);
            let result = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(values);
            _mm_storeu_si128(dst.as_mut_ptr().add(i).cast(), result);
        }
        dst.set_len(end);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_bf16_inputs_and_unaligned_tails() {
        let mut raw = vec![0u8];
        raw.extend((0..=u16::MAX).flat_map(u16::to_le_bytes));
        let mut out = vec![f16::ONE; 17];
        for len in [65536, 1023, 16, 9, 8, 7, 1, 0] {
            bf16_to_f16(&raw[1..1 + len * 2], &mut out);
            assert_eq!(out.len(), len);
            for (i, actual) in out.iter().enumerate() {
                let expected = f16::from_f32(bf16::from_bits(i as u16).to_f32());
                if expected.is_nan() {
                    assert!(actual.is_nan());
                } else {
                    assert_eq!(actual.to_bits(), expected.to_bits(), "0x{i:04x}");
                }
            }
        }
    }
}
