//! Replay a tools/solver_export.py capture through the normal public sampler.
//! The only model inputs here are recorded, post-CFG velocities.
use anima_sampler::{CpuRng, Sampler, Scheduler, sample, sigmas};
use anyhow::{Context, Result, ensure};
use std::{env, fs, io::Write, path::Path};

const STEPS: usize = 8;
const SHIFT: f32 = 3.;
const LENGTH: usize = 16 * (384 / 8) * (256 / 8);

fn tensor(path: &Path, count: usize) -> Result<Vec<f32>> {
    let data = fs::read(path).with_context(|| path.display().to_string())?;
    ensure!(
        data.len() == 4 * count,
        "wrong length at {}",
        path.display()
    );
    let values: Vec<_> = data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|s| f32::from_le_bytes(*s))
        .collect();
    ensure!(
        values.iter().all(|x| x.is_finite()),
        "bad input at {}",
        path.display()
    );
    Ok(values)
}

fn save(path: &Path, values: &[f32]) -> Result<()> {
    let data: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    fs::write(path, data)?;
    Ok(())
}

// Independent diagnostics only. The exported coefficients never feed sample().
// The analysis verifies that these coefficients reconstruct every output bit.
fn diagnostics(path: &Path, sampler: Sampler, grid: &[f32]) -> Result<()> {
    let mut out = fs::File::create(path)?;
    if sampler == Sampler::EulerA {
        writeln!(out, "down,ratio,scale,up")?;
    } else {
        writeln!(out, "now,next,h,a,b,k")?;
    }
    for (i, pair) in grid[..grid.len() - 1].windows(2).enumerate() {
        let (s, t) = (pair[0], pair[1]);
        if sampler == Sampler::EulerA {
            let down = t * (1. + (t / s - 1.));
            let ratio = down / s;
            let scale = (1. - t) / (1. - down);
            let up = (t * t - down.powi(2) * (1. - t).powi(2) / (1. - down).powi(2))
                .max(0.)
                .sqrt();
            writeln!(out, "{down},{ratio},{scale},{up}")?;
        } else {
            let now = -s.ln();
            let next = -t.ln();
            let h = next - now;
            let a = (-next).exp() / (-now).exp();
            let b = (-f64::from(-h).exp_m1()) as f32;
            let k = if i > 0 {
                1. / (2. * ((now + grid[i - 1].ln()) / h))
            } else {
                0.
            };
            writeln!(out, "{now},{next},{h},{a},{b},{k}")?;
        }
    }
    Ok(())
}

fn replay(dir: &Path, sampler: Sampler, scheduler: Scheduler) -> Result<()> {
    let recorded = tensor(&dir.join("sigmas.bin"), STEPS + 1)?;
    let grid = sigmas(scheduler, STEPS, SHIFT)?;
    ensure!(
        recorded == grid,
        "mismatched schedule: {grid:?} vs {recorded:?}"
    );
    let output = dir.join("rust");
    fs::create_dir_all(&output)?;
    diagnostics(&output.join("scalars.csv"), sampler, &grid)?;
    let initial = tensor(&dir.join("noise.bin"), LENGTH)?;
    let n = if sampler == Sampler::EulerA {
        STEPS - 1
    } else {
        0
    };
    let mut draws = (1..=n)
        .map(|i| tensor(&dir.join(format!("draw{i}.bin")), LENGTH))
        .collect::<Result<Vec<_>>>()?
        .into_iter();

    // Also measure the current Rust RNG, independently of the recorded inputs.
    let mut rng = CpuRng::new(1234);
    for i in 0..=n {
        save(&output.join(format!("draw{i}.bin")), &rng.sample(LENGTH))?;
    }
    let mut predictions = 0;
    let mut completed = 0;
    let result = sample(
        sampler,
        scheduler,
        STEPS,
        SHIFT,
        initial,
        &mut |_| draws.next().unwrap_or_default(),
        &mut |i, _, sigma| {
            ensure!(
                predictions == i && sigma == recorded[i],
                "unexpected evaluation"
            );
            predictions += 1;
            tensor(&dir.join(format!("velocity{predictions}.bin")), LENGTH)
        },
        &mut |i, x| {
            completed += 1;
            ensure!(i == completed, "unexpected step {i}");
            save(&output.join(format!("step{i}.bin")), x)
        },
    )?;
    ensure!(
        predictions == STEPS && completed == STEPS && draws.len() == 0,
        "incomplete replay"
    );
    ensure!(
        result == tensor(&output.join(format!("step{STEPS}.bin")), LENGTH)?,
        "final output mismatch"
    );
    println!("{sampler:?}/{scheduler:?}: {completed} complete updates, {n} recorded increments");
    Ok(())
}

fn main() -> Result<()> {
    let root = env::args_os()
        .nth(1)
        .context("usage: solver_replay <export directory>")?;
    let root = Path::new(&root);
    replay(&root.join("euler-a"), Sampler::EulerA, Scheduler::Simple)?;
    replay(&root.join("dpmpp-2m"), Sampler::Dpm2m, Scheduler::Normal)
}
