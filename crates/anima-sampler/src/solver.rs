//! Rectified-flow solvers. The model callback returns CFG velocity, while
//! DPM methods use the denoised estimate x0 = x - sigma * velocity.
use anyhow::{Result, ensure};
use std::str::FromStr;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sampler {
    Euler,
    EulerA,
    Dpm2m,
    DpmSde,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scheduler {
    /// Linearly spaced flow times from 1 to 0 before applying the shift.
    Uniform,
    /// Reverse lookup from Forge's 1000-element shifted training schedule.
    Simple,
    /// Forge Normal with the model's minimum sigma as the last timestep.
    Normal,
    /// Karras ramp, rho = 7.
    Karras,
}

impl FromStr for Sampler {
    type Err = String;
    fn from_str(raw: &str) -> Result<Self, String> {
        match raw
            .to_ascii_lowercase()
            .replace([' ', '_', '-'], "")
            .as_str()
        {
            "euler" => Ok(Self::Euler),
            "eulera" | "eulerancestral" => Ok(Self::EulerA),
            "dpm2m" | "dpmpp2m" | "dpm++2m" => Ok(Self::Dpm2m),
            "dpmsde" | "dpmppsde" | "dpm++sde" => Ok(Self::DpmSde),
            _ => Err(format!("unknown sampler {raw}")),
        }
    }
}

impl FromStr for Scheduler {
    type Err = String;
    fn from_str(raw: &str) -> Result<Self, String> {
        match raw.to_ascii_lowercase().as_str() {
            "uniform" => Ok(Self::Uniform),
            "simple" => Ok(Self::Simple),
            "normal" => Ok(Self::Normal),
            "karras" => Ok(Self::Karras),
            _ => Err(format!("unknown scheduler {raw}")),
        }
    }
}

fn shifted(t: f32, shift: f32) -> f32 {
    shift * t / (1. + (shift - 1.) * t)
}

// torch.linspace on the host constructs the second half backwards from end.
// Interpolating (1-ramp) + end*ramp loses low bits near the small endpoint.
fn linspace(start: f32, end: f32, i: usize, count: usize) -> f32 {
    let step = (end - start) / (count - 1) as f32;
    if i < count / 2 {
        start + step * i as f32
    } else {
        end - step * (count - 1 - i) as f32
    }
}

pub fn sigmas(scheduler: Scheduler, steps: usize, shift: f32) -> Result<Vec<f32>> {
    // The public benchmark helper checks full Forge noise and schedules.
    prediction_grid(scheduler, steps, shift, true)
}

fn prediction_grid(
    scheduler: Scheduler,
    steps: usize,
    shift: f32,
    predicts_clean: bool,
) -> Result<Vec<f32>> {
    ensure!(steps > 0 && steps <= 1 << 24, "steps outside f32 grid");
    ensure!(
        shift > 0. && shift.is_finite(),
        "expected a positive finite shift"
    );
    if scheduler == Scheduler::Simple {
        ensure!(
            steps <= 1000,
            "simple scheduler has only 1000 training times"
        );
    }
    let low = shifted(0.001, shift);
    let mut out = Vec::with_capacity(steps + 1);
    for i in 0..steps {
        let ramp = i as f32 / (steps - 1).max(1) as f32;
        let s = if i == 0 {
            1.
        } else {
            match scheduler {
                // The two independent oracles use different FP32 grids.
                // Full Forge (clean predictions) uses arange / steps.
                // The Precise velocity reference uses inclusive linspace.
                Scheduler::Uniform if predicts_clean => {
                    shifted((steps - i) as f32 / steps as f32, shift)
                }
                Scheduler::Uniform => shifted(linspace(1., 0., i, steps + 1), shift),
                Scheduler::Simple => {
                    let index = (i as f64 * (1000. / steps as f64)) as usize;
                    shifted((1000 - index) as f32 / 1000., shift)
                }
                // Anima's timestep(sigma) is identity, so Forge's "Normal"
                // applies sigma() to a ramp ending at the already shifted min.
                Scheduler::Normal => shifted(linspace(1., low, i, steps), shift),
                Scheduler::Karras => (1. + ramp * (low.powf(1. / 7.) - 1.)).powi(7),
            }
        };
        out.push(s);
    }
    out.push(0.);
    ensure!(
        out.windows(2).all(|p| p[0] > p[1]),
        "degenerate sigma schedule"
    );
    Ok(out)
}

fn validate(x: &[f32], expected: usize) -> Result<()> {
    ensure!(x.len() == expected && expected > 0, "invalid latent length");
    ensure!(
        x.iter().all(|v| v.is_finite()),
        "non-finite latent or velocity"
    );
    Ok(())
}

// DPM++ SDE with eta=1. In half-log-SNR coordinates, exp(-lambda)=s/(1-s).
// Express sigma_down via the ratio of the endpoints to avoid cancellation.
fn sde_update(x: &[f32], denoised: &[f32], noise: &[f32], s: f32, t: f32) -> Vec<f32> {
    let ratio = (t * (1. - s)) / (s * (1. - t));
    let carry = (t / s) * ratio;
    let clean = (1. - t) * (1. - ratio * ratio);
    let stochastic = t * (1. - ratio * ratio).max(0.).sqrt();
    x.iter()
        .zip(denoised)
        .zip(noise)
        .map(|((&x, &d), &z)| carry * x + clean * d + stochastic * z)
        .collect()
}

fn denoise(x: &[f32], v: &mut [f32], sigma: f32) {
    for (&x, v) in x.iter().zip(v) {
        *v = x - sigma * *v;
    }
}

// One scalar per step. Some expm1f implementations round to the wrong side
// of a binary32 midpoint. Keep the time grid and all latent operations in f32.
fn dpm_weight(h: f32) -> f32 {
    (-f64::from(-h).exp_m1()) as f32
}

type Predict<'a> = dyn FnMut(usize, &[f32], f32) -> Result<Vec<f32>> + 'a;
type After<'a> = dyn FnMut(usize, &[f32]) -> Result<()> + 'a;

/// Integrate from noise to x0, invoking predict with the zero-based step and
/// after with the completed step count. Noise requests specify element counts.
/// DPM++ SDE evaluates two velocities per nonterminal step. Its Brownian
/// increments share the correct covariance but do not use torchsde's seed tree.
#[allow(clippy::too_many_arguments)]
pub fn sample(
    sampler: Sampler,
    scheduler: Scheduler,
    steps: usize,
    shift: f32,
    initial: Vec<f32>,
    noise: &mut dyn FnMut(usize) -> Vec<f32>,
    predict: &mut Predict<'_>,
    after: &mut After<'_>,
) -> Result<Vec<f32>> {
    sample_with_math(
        sampler,
        scheduler,
        steps,
        shift,
        initial,
        noise,
        predict,
        after,
        |_| Ok(None),
    )
}

/// Evaluate all DPM++ 2M log-time coefficients in the selected device's
/// math library in a single call. The callback sees only positive sigmas.
/// Returning None selects the portable scalar calculation used by sample.
#[allow(clippy::too_many_arguments)]
pub fn sample_with_math(
    sampler: Sampler,
    scheduler: Scheduler,
    steps: usize,
    shift: f32,
    initial: Vec<f32>,
    noise: &mut dyn FnMut(usize) -> Vec<f32>,
    predict: &mut Predict<'_>,
    after: &mut After<'_>,
    math: impl FnOnce(&[f32]) -> Result<Option<Vec<[f32; 3]>>>,
) -> Result<Vec<f32>> {
    sample_predictions(
        sampler, scheduler, steps, shift, initial, noise, predict, after, math, false,
    )
}

/// Full Forge applies CFG to the two denoised estimates. The independent
/// high-precision reference applies it to velocities before this conversion.
#[allow(clippy::too_many_arguments)]
pub fn sample_predictions(
    sampler: Sampler,
    scheduler: Scheduler,
    steps: usize,
    shift: f32,
    initial: Vec<f32>,
    noise: &mut dyn FnMut(usize) -> Vec<f32>,
    predict: &mut Predict<'_>,
    after: &mut After<'_>,
    math: impl FnOnce(&[f32]) -> Result<Option<Vec<[f32; 3]>>>,
    predicts_clean: bool,
) -> Result<Vec<f32>> {
    let to_clean = |x: &[f32], v: &mut [f32], s: f32| {
        if !predicts_clean {
            denoise(x, v, s);
        }
    };
    let mut times = prediction_grid(scheduler, steps, shift, predicts_clean)?;
    let coeff = if sampler == Sampler::Dpm2m && steps > 1 {
        math(&times[..steps])?
    } else {
        None
    };
    if let Some(grid) = &coeff {
        ensure!(
            grid.len() == steps - 1 && grid.iter().flatten().all(|v| v.is_finite()),
            "invalid DPM++ coefficient table"
        );
    }
    if sampler == Sampler::DpmSde {
        times[0] = shifted(1. - 1e-4, shift);
        ensure!(
            times[0] < 1. && times[0] > times[1],
            "invalid SDE start time"
        );
    }
    let mut x = initial;
    let n = x.len();
    validate(&x, n)?;
    let mut previous: Option<Vec<f32>> = None;
    for (i, pair) in times.windows(2).enumerate() {
        let (s, t) = (pair[0], pair[1]);
        let mut v = predict(i, &x, s)?;
        validate(&v, n)?;
        match sampler {
            Sampler::Euler => {
                for (xi, vi) in x.iter_mut().zip(v) {
                    let velocity = if predicts_clean { (*xi - vi) / s } else { vi };
                    *xi += velocity * (t - s);
                }
            }
            _ if t == 0. => {
                to_clean(&x, &mut v, s);
                x = v;
            }
            Sampler::EulerA => {
                // Forge sample_euler_ancestral_RF, eta=1.
                let down = t * (1. + (t / s - 1.));
                let ratio = down / s;
                let scale = (1. - t) / (1. - down);
                let up = (t * t - down.powi(2) * (1. - t).powi(2) / (1. - down).powi(2))
                    .max(0.)
                    .sqrt();
                to_clean(&x, &mut v, s);
                let z = noise(n);
                validate(&z, n)?;
                for ((xi, clean), zi) in x.iter_mut().zip(v).zip(z) {
                    *xi = scale * (ratio * *xi + (1. - ratio) * clean) + zi * up;
                }
            }
            Sampler::Dpm2m => {
                to_clean(&x, &mut v, s);
                // Keep the log-time construction and expm1. Using a ratio
                // followed by subtraction is inaccurate for close endpoints.
                let [a, b, k] = if let Some(grid) = &coeff {
                    grid[i]
                } else {
                    let now = -s.ln();
                    let next = -t.ln();
                    let h = next - now;
                    let a = (-next).exp() / (-now).exp();
                    let b = dpm_weight(h);
                    let k = if i == 0 {
                        0.
                    } else {
                        let r = (now + times[i - 1].ln()) / h;
                        1. / (2. * r)
                    };
                    [a, b, k]
                };
                if let Some(old) = previous {
                    for ((xi, &d), last) in x.iter_mut().zip(&v).zip(old) {
                        *xi = a * *xi + b * ((1. + k) * d - k * last);
                    }
                } else {
                    for (xi, &d) in x.iter_mut().zip(&v) {
                        *xi = a * *xi + b * d;
                    }
                }
                previous = Some(v);
            }
            Sampler::DpmSde => {
                to_clean(&x, &mut v, s);
                let mid = 1. / (1. + (((1. - s) * (1. - t)) / (s * t)).sqrt());
                ensure!(s > mid && mid > t, "SDE midpoint lost precision");
                let mut z1 = noise(n);
                validate(&z1, n)?;
                let y = sde_update(&x, &v, &z1, s, mid);
                validate(&y, n)?;
                let mut mid_v = predict(i, &y, mid)?;
                validate(&mid_v, n)?;
                to_clean(&y, &mut mid_v, mid);
                // Brownian increments on [s,mid] and [mid,t] are independent.
                // The full interval reuses the first increment.
                let z2 = noise(n);
                validate(&z2, n)?;
                let a = ((s - mid) / (s - t)).sqrt();
                let b = ((mid - t) / (s - t)).sqrt();
                for (first, second) in z1.iter_mut().zip(z2) {
                    *first = a * *first + b * second;
                }
                x = sde_update(&x, &mid_v, &z1, s, t);
            }
        }
        validate(&x, n)?;
        after(i + 1, &x)?;
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_coefficients_are_checked_before_prediction() {
        for table in [vec![], vec![[1., f32::NAN, 0.]]] {
            let r = sample_with_math(
                Sampler::Dpm2m,
                Scheduler::Uniform,
                2,
                1.,
                vec![1.],
                &mut |_| unreachable!(),
                &mut |_, _, _| unreachable!(),
                &mut |_, _| unreachable!(),
                |grid| {
                    assert_eq!(grid, [1., 0.5]);
                    Ok(Some(table))
                },
            );
            assert!(r.is_err());
        }
    }

    #[test]
    fn dpm_weight_rounding() {
        // Round 1-exp(-h) to f32 after a 70-digit Decimal evaluation.
        // 0x3ef77f88 is step 6 of the eight-step Normal / shift 3 trace.
        for (input, expected) in [
            (0x33d6bf95, 0x33d6bf94),
            (0x3dcccccd, 0x3dc2e49a),
            (0x3ef77f88, 0x3ec441b2),
            (0x40688ea8, 0x3f793caa),
        ] {
            assert_eq!(dpm_weight(f32::from_bits(input)).to_bits(), expected);
        }
    }

    #[test]
    fn uniform_matches_host_grid_before_flow_shift() -> Result<()> {
        // Independent CPU float32 torch.linspace(1, 0, steps + 1).
        // Check both halves, including every point changed by direct division.
        for (steps, expected) in [
            (
                12,
                &[
                    0x3f800000, 0x3f6aaaab, 0x3f555555, 0x3f400000, 0x3f2aaaaa, 0x3f155555,
                    0x3f000000, 0x3ed55556, 0x3eaaaaab, 0x3e800000, 0x3e2aaaab, 0x3daaaaab, 0,
                ][..],
            ),
            (
                20,
                &[
                    0x3f800000, 0x3f733333, 0x3f666666, 0x3f59999a, 0x3f4ccccd, 0x3f400000,
                    0x3f333333, 0x3f266666, 0x3f19999a, 0x3f0ccccc, 0x3f000000, 0x3ee66667,
                    0x3ecccccd, 0x3eb33333, 0x3e99999a, 0x3e800000, 0x3e4ccccd, 0x3e19999a,
                    0x3dcccccd, 0x3d4ccccd, 0,
                ][..],
            ),
            (
                28,
                &[
                    0x3f800000, 0x3f76db6e, 0x3f6db6db, 0x3f649249, 0x3f5b6db7, 0x3f524924,
                    0x3f492492, 0x3f400000, 0x3f36db6e, 0x3f2db6db, 0x3f249249, 0x3f1b6db6,
                    0x3f124924, 0x3f092492, 0x3f000000, 0x3eedb6dc, 0x3edb6db8, 0x3ec92493,
                    0x3eb6db6e, 0x3ea4924a, 0x3e924925, 0x3e800000, 0x3e5b6db8, 0x3e36db6e,
                    0x3e124925, 0x3ddb6db8, 0x3d924925, 0x3d124925, 0,
                ][..],
            ),
        ] {
            let grid = prediction_grid(Scheduler::Uniform, steps, 1., false)?;
            let mixed = sigmas(Scheduler::Uniform, steps, 1.)?;
            assert_eq!(mixed, prediction_grid(Scheduler::Uniform, steps, 1., true)?);
            assert_ne!(mixed, grid);
            for (i, &s) in mixed.iter().enumerate() {
                assert_eq!(
                    s.to_bits(),
                    (((steps - i) as f32) / (steps as f32)).to_bits()
                );
            }
            assert_eq!(
                grid.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                expected
            );
        }
        Ok(())
    }

    #[test]
    fn normal_grid_uses_both_endpoints() -> Result<()> {
        // Original Forge normal_scheduler + PredictionDiscreteFlow, multiplier 1.
        for (steps, expected) in [
            (
                8,
                &[
                    0x3f800000, 0x3f729225, 0x3f61fe60, 0x3f4d03ad, 0x3f319c6c, 0x3f0c4cb7,
                    0x3ead0ab1, 0x3c124925, 0,
                ][..],
            ),
            (
                12,
                &[
                    0x3f800000, 0x3f77c4ad, 0x3f6e67ac, 0x3f63a8d9, 0x3f5733a4, 0x3f48962c,
                    0x3f373360, 0x3f222c6f, 0x3f083a44, 0x3eced0f5, 0x3e724452, 0x3c124925, 0,
                ][..],
            ),
        ] {
            assert_eq!(
                sigmas(Scheduler::Normal, steps, 3.)?
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>(),
                expected
            );
        }
        Ok(())
    }

    // Exported from Forge's k_diffusion/sampling.py with x(1)=0.83,
    // v(x,t)=sin(x+t), shift=3, six steps, eta=1, and individual Gaussian
    // draws replaced by reproducible scalar inputs sin(0.9*j), j=1,2,...
    // SDE combines the two increments by their relative interval lengths.
    // Testing the integrator independently of the networks isolates ordering.
    #[test]
    fn forge_solver_traces() -> Result<()> {
        use Sampler::*;
        use Scheduler::*;
        let cases = [
            (
                Euler,
                Uniform,
                [
                    0.7695879, 0.6899758, 0.58286303, 0.4370889, 0.24338037, 0.02598679,
                ],
            ),
            (
                EulerA,
                Simple,
                [
                    1.011022,
                    1.2385585,
                    1.0211909,
                    0.37377876,
                    -0.25780645,
                    -0.30192894,
                ],
            ),
            (
                Dpm2m,
                Normal,
                [
                    0.75590324, 0.6499347, 0.49969596, 0.30127326, 0.57173866, 0.5668406,
                ],
            ),
            (
                DpmSde,
                Karras,
                [
                    0.34668854,
                    0.11877184,
                    -0.060499646,
                    -0.050702043,
                    -0.041119713,
                    -0.041005593,
                ],
            ),
        ];
        for (solver, schedule, target) in cases {
            let mut draws = 0;
            let mut trace = Vec::new();
            let mut calls = Vec::new();
            let result = sample(
                solver,
                schedule,
                6,
                3.,
                vec![0.83],
                &mut |n| {
                    draws += 1;
                    vec![(0.9f64 * draws as f64).sin() as f32; n]
                },
                &mut |i, x, t| {
                    calls.push(i);
                    Ok(vec![(x[0] + t).sin()])
                },
                &mut |i, x| {
                    assert_eq!(i, trace.len() + 1);
                    trace.push(x[0]);
                    Ok(())
                },
            )?;
            assert_eq!(trace.len(), 6);
            assert_eq!(result[0], trace[5]);
            assert_eq!(calls.len(), if solver == DpmSde { 11 } else { 6 });
            assert_eq!(
                draws,
                match solver {
                    DpmSde => 10,
                    EulerA => 5,
                    _ => 0,
                }
            );
            for (measured, expected) in trace.into_iter().zip(target) {
                assert!(
                    (measured - expected).abs() < 2e-5,
                    "{solver:?}: {measured} vs {expected}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn rejects_invalid_grids_and_predictions() {
        assert!(sigmas(Scheduler::Normal, 0, 1.).is_err());
        assert!(sigmas(Scheduler::Simple, 1001, 1.).is_err());
        assert!(sigmas(Scheduler::Karras, 5, f32::NAN).is_err());
        for solver in [
            Sampler::Euler,
            Sampler::EulerA,
            Sampler::Dpm2m,
            Sampler::DpmSde,
        ] {
            for bad in [vec![], vec![f32::INFINITY]] {
                let result = sample(
                    solver,
                    Scheduler::Uniform,
                    4,
                    1.,
                    vec![1.],
                    &mut |_| unreachable!(),
                    &mut |_, _, _| Ok(bad.clone()),
                    &mut |_, _| unreachable!(),
                );
                assert!(result.is_err());
            }
        }
    }

    #[test]
    fn complete_grids_and_cancellation() -> Result<()> {
        for s in [
            Scheduler::Uniform,
            Scheduler::Simple,
            Scheduler::Normal,
            Scheduler::Karras,
        ] {
            assert_eq!(sigmas(s, 1, 3.)?, [1., 0.]);
            let grid = sigmas(s, 28, 3.)?;
            assert_eq!(grid.len(), 29);
            assert_eq!(grid[0], 1.);
            assert_eq!(grid[28], 0.);
        }
        let mut calls = 0;
        let result = sample(
            Sampler::Euler,
            Scheduler::Uniform,
            3,
            1.,
            vec![0.],
            &mut |_| unreachable!(),
            &mut |_, _, _| {
                calls += 1;
                Ok(vec![1.])
            },
            &mut |i, _| {
                ensure!(i < 2, "stop");
                Ok(())
            },
        );
        assert_eq!(calls, 2);
        assert_eq!(result.unwrap_err().to_string(), "stop");
        Ok(())
    }
}
