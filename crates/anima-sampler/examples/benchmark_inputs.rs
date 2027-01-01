//! Emit the production sigma grid, then each native random draw as little-endian
//! f32 for offline comparison with the Forge worker. Never reads reference data.
use anima_sampler::{CpuRng, NvRng, Scheduler, sigmas};
use anyhow::{Result, ensure};
use std::{
    env,
    io::{BufWriter, Write},
};

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    ensure!(
        args.len() == 8,
        "usage: benchmark_inputs SCHEDULER STEPS SHIFT CPU|NV SEED IMAGES VALUES_PER_DRAW DRAWS_PER_IMAGE"
    );
    let scheduler = args[0].parse::<Scheduler>().map_err(anyhow::Error::msg)?;
    let steps = args[1].parse::<usize>()?;
    let shift = args[2].parse::<f32>()?;
    ensure!(matches!(args[3].as_str(), "CPU" | "NV"), "invalid RNG");
    let seed = args[4].parse::<u64>()?;
    let images = args[5].parse::<u64>()?;
    let elements = args[6].parse::<usize>()?;
    let draws = args[7].parse::<usize>()?;
    ensure!(
        images > 0 && elements > 0 && elements <= 1 << 26 && draws <= steps,
        "invalid image count or draw size"
    );
    let end = seed
        .checked_add(images)
        .ok_or_else(|| anyhow::anyhow!("seed overflow"))?;
    let mut out = BufWriter::new(std::io::stdout().lock());
    let mut emit = |values: Vec<f32>| -> Result<()> {
        for value in values {
            out.write_all(&value.to_le_bytes())?;
        }
        Ok(())
    };
    emit(sigmas(scheduler, steps, shift)?)?;
    for seed in seed..end {
        let mut cpu = CpuRng::new(seed);
        let mut nv = NvRng::new(seed);
        for _ in 0..draws {
            emit(if args[3] == "NV" {
                nv.sample(elements)
            } else {
                cpu.sample(elements)
            })?;
        }
    }
    out.flush()?;
    Ok(())
}
