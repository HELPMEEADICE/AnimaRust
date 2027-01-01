//! Reproducible noise streams for Forge CPU and NV modes.
//!
//! Each image gets an independent stream. Keep the stream after the initial
//! draw for ancestral noise. Re-seeding per step changes the sample sequence.

mod normal_math;

/// Torch CPU's contiguous float32 normal sampler. MT19937 uses the low 32 bits
/// of the seed. Vector math in different Torch builds can differ by a few ulps.
#[derive(Clone)]
pub struct CpuRng {
    state: [u32; 624],
    cursor: usize,
    spare: Option<f64>,
}

impl CpuRng {
    pub fn new(seed: u64) -> Self {
        let mut state = [0; 624];
        state[0] = seed as u32;
        for i in 1..state.len() {
            let prev = state[i - 1];
            state[i] = (prev ^ (prev >> 30))
                .wrapping_mul(1_812_433_253)
                .wrapping_add(i as u32);
        }
        Self {
            state,
            cursor: 0,
            spare: None,
        }
    }

    // Update one element per draw. Each wrap sees the newly twisted words.
    fn word(&mut self) -> u32 {
        let i = self.cursor;
        self.cursor = (i + 1) % 624;
        let mixed = (self.state[i] & 0x8000_0000) | (self.state[self.cursor] & 0x7fff_ffff);
        let feedback = if mixed & 1 == 1 { 0x9908_b0df } else { 0 };
        let mut v = self.state[(i + 397) % 624] ^ (mixed >> 1) ^ feedback;
        self.state[i] = v;
        v ^= v >> 11;
        v ^= (v << 7) & 0x9d2c_5680;
        v ^= (v << 15) & 0xefc6_0000;
        v ^ (v >> 18)
    }

    fn uniform64(&mut self) -> f64 {
        let bits = ((self.word() as u64) << 32) | self.word() as u64;
        (bits & ((1 << 53) - 1)) as f64 / ((1u64 << 53) as f64)
    }

    fn scalar(&mut self) -> f32 {
        if let Some(v) = self.spare.take() {
            return v as f32;
        }
        let (sin, cos) = (self.uniform64() * std::f64::consts::TAU).sin_cos();
        let radius = (-2.0 * (-self.uniform64()).ln_1p()).sqrt();
        self.spare = Some(radius * sin);
        (radius * cos) as f32
    }

    fn block(&mut self, out: &mut [f32]) {
        let (a, b) = out.split_at_mut(8);
        for r in a.iter_mut() {
            *r = (self.word() & 0xff_ffff) as f32 / 16_777_216.;
        }
        for (x, y) in a.iter_mut().zip(b) {
            let phase = (self.word() & 0xff_ffff) as f32 / 16_777_216.;
            let radius = (-2.0 * normal_math::log_unit(1.0 - *x)).sqrt();
            let (sin, cos) = normal_math::sin_cos_unit(phase);
            // ATen normal_fill_16_AVX2 finishes with fmadd(n, std, mean).
            // For std=1 and mean=+0 the add still turns a -0 product into +0.
            *x = radius * cos + 0.0;
            *y = radius * sin + 0.0;
        }
    }

    /// Mirrors ATen's 16-wide Box-Muller grouping, including the overlapping
    /// last block for nonmultiples of 16 and the scalar path for shorter draws.
    pub fn sample(&mut self, len: usize) -> Vec<f32> {
        if len < 16 {
            return (0..len).map(|_| self.scalar()).collect();
        }
        let mut result = vec![0.0; len];
        for block in result.as_chunks_mut::<16>().0 {
            self.block(block);
        }
        if !len.is_multiple_of(16) {
            for _ in 0..len % 16 {
                self.word();
            }
            self.block(&mut result[len - 16..]);
        }
        result
    }
}

/// Forge's NV mode. A stream offset counts draws, not output elements.
/// This layout matches modules/rng_philox.py independently of CUDA grid shape.
#[derive(Clone)]
pub struct NvRng {
    seed: u64,
    offset: u32,
}

impl NvRng {
    pub fn new(seed: u64) -> Self {
        Self { seed, offset: 0 }
    }

    fn element(&self, i: u32) -> f32 {
        let mut words = [self.offset, 0, i, 0];
        let (mut k0, mut k1) = (self.seed as u32, (self.seed >> 32) as u32);
        for _ in 0..10 {
            let a = u64::from(words[0]) * 0xd251_1f53;
            let b = u64::from(words[2]) * 0xcd9e_8d57;
            words = [
                (b >> 32) as u32 ^ k0 ^ words[1],
                b as u32,
                (a >> 32) as u32 ^ k1 ^ words[3],
                a as u32,
            ];
            k0 = k0.wrapping_add(0x9e37_79b9);
            k1 = k1.wrapping_add(0xbb67_ae85);
        }
        // NumPy promotes u32 x f32 to f64, but its constant 2*pi is already f32.
        let u = (f64::from(words[0]) + 0.5) / 4_294_967_296.0;
        let v = (f64::from(words[1]) + 0.5) / 4_294_967_296.0;
        ((-2.0 * u.ln()).sqrt() * (v * f64::from(std::f32::consts::TAU)).sin()) as f32
    }

    pub fn sample(&mut self, len: usize) -> Vec<f32> {
        assert!(
            len as u64 <= (1u64 << 32),
            "NV stream index exceeds 32 bits"
        );
        let result = (0..len).map(|i| self.element(i as u32)).collect();
        self.offset = self.offset.wrapping_add(1);
        result
    }
}

/// First contiguous CPU draw for one image.
pub fn noise(seed: u64, len: usize) -> Vec<f32> {
    CpuRng::new(seed).sample(len)
}

/// First Forge NV draw for one image.
pub fn philox(seed: u64, len: usize) -> Vec<f32> {
    NvRng::new(seed).sample(len)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.iter().zip(expected) {
            assert!((a - b).abs() <= 5e-7, "{a} vs {b}");
        }
    }

    #[test]
    fn torch_cpu_short_and_tail() {
        assert!(noise(0, 0).is_empty());
        close(
            &noise(1234, 5),
            &[0.04613046, 0.40240282, -1.0115291, 0.21673824, -0.6122731],
        );
        close(
            &noise(1234, 17)[..4],
            &[-0.11171857, -0.09228753, -0.7049197, -1.6023622],
        );
    }

    #[test]
    fn torch_avx2_zero_radius() {
        // torch.randn(2048, generator=torch.Generator().manual_seed(102011))
        // has a zero radial uniform with both sin and cos positive. Compare
        // the signs explicitly because floating-point equality ignores them.
        let draw = noise(102_011, 2048);
        let zeros: Vec<_> = draw
            .iter()
            .filter(|&&x| x == 0.0)
            .map(|x| x.to_bits())
            .collect();
        assert_eq!(zeros, [0, 0]);
        assert_eq!(
            draw.iter()
                .fold(0u64, |s, v| s.wrapping_mul(31) ^ u64::from(v.to_bits())),
            0xc487b458e27051e2
        );
    }

    #[test]
    fn torch_avx2_ancestral_stream() {
        // Eight full draws, computed with torch.randn(generator=CPU,
        // dtype=float32) for 16*32*48 elements. Fold in every sample bit.
        let mut cpu = CpuRng::new(1234);
        for expected in [
            0x8525421c03f16272,
            0x19c232d275d390e5,
            0x1ffd79dd46bfd2b6,
            0x67daa4a40dec3f69,
            0xf21362ae7bb5c93a,
            0xb0c96fdf83265026,
            0x361eb47b18514511,
            0x4b83142e70438a3d,
        ] {
            assert_eq!(
                cpu.sample(24576)
                    .iter()
                    .fold(0u64, |s, v| s.wrapping_mul(31) ^ u64::from(v.to_bits())),
                expected
            );
        }
    }

    #[test]
    fn torch_cpu_consecutive_draws() {
        let mut cpu = CpuRng::new(1234);
        let image = cpu.sample(65_536);
        close(
            &image[..4],
            &[-0.11171857, -0.4965901, 0.1630737, -0.88168776],
        );
        close(&image[65_534..], &[-0.87984157, -0.36570412]);
        close(
            &cpu.sample(17)[..4],
            &[0.6788241, 0.5064146, -0.20641132, -0.11453879],
        );
        close(
            &cpu.sample(4),
            &[0.8244733, 1.0807592, -0.35612214, 0.5675476],
        );
    }

    #[test]
    fn forge_nv_seed_and_offset() {
        let mut nv = NvRng::new(0);
        close(
            &nv.sample(4),
            &[-0.9246624, -0.42534396, -2.6438458, 0.14518388],
        );
        close(
            &nv.sample(4),
            &[0.18082589, -0.5522627, 0.9238134, -0.73497033],
        );
        close(
            &philox((1u64 << 36) + 177, 4),
            &[1.4593258, -0.36311695, -0.26335394, 0.0469348],
        );
    }
}
mod solver;
pub use solver::{Sampler, Scheduler, sample, sample_predictions, sample_with_math, sigmas};
