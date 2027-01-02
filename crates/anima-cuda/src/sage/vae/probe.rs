//! Fixed-input convolution diagnostics for check_sage --conv-orders.
//! Each layer and each Forge strip starts from its own captured BF16 input.
//! No candidate output feeds another operator or enters production decoding.
use super::*;
use std::{ops::Range, path::Path};

const STRIP_ELEMS: usize = 1 << 24;
const SCOPE: &str = "fixed_input_wan_convolution";

struct Layer {
    prefix: String,
    input: String,
    grid: Grid,
    // Convolution input channels, output channels and spatial kernel.
    shape: [usize; 3],
    // Forge strip_apply uses the *block's* input channels for both
    // residual convolutions, even if the first one changes that count.
    strip: [usize; 3], // channels (0 = whole), halo, spatial scale
}

fn layers(mut grid: Grid) -> Result<Vec<Layer>> {
    let mut result = Vec::new();
    let whole = [0, 0, 1];
    let mut push = |prefix: &str, input: &str, grid, shape, strip| {
        result.push(Layer {
            prefix: prefix.into(),
            input: input.into(),
            grid,
            shape,
            strip,
        });
    };
    push("conv2", "conv2.in", grid, [16, 16, 1], whole);
    push("decoder.conv1", "conv2", grid, [16, 384, 3], whole);
    let mut channels = 384;
    for index in 0..18 {
        if index == 1 {
            push(
                "decoder.middle.1.to_qkv",
                "decoder.middle.1.norm",
                grid,
                [384, 1152, 1],
                whole,
            );
            push(
                "decoder.middle.1.proj",
                "decoder.middle.1.proj.in",
                grid,
                [384, 384, 1],
                whole,
            );
            continue;
        }
        let name = if index < 3 {
            format!("decoder.middle.{index}")
        } else {
            format!("decoder.upsamples.{}", index - 3)
        };
        if matches!(index, 6 | 10 | 14) {
            grid = grid.upsample()?;
            // The Upsample forward hook supplies the already doubled tensor.
            push(
                &format!("{name}.resample.1"),
                &format!("{name}.resample.0"),
                grid,
                [channels, channels / 2, 3],
                [channels, 1, 2],
            );
            channels /= 2;
            continue;
        }
        let output = if index == 7 { 384 } else { channels };
        let strip = [channels, 2, 1];
        let residual = format!("{name}.residual");
        for (src, dst, c) in [(1, 2, channels), (5, 6, output)] {
            push(
                &format!("{residual}.{dst}"),
                &format!("{residual}.{src}"),
                grid,
                [c, output, 3],
                strip,
            );
        }
        if channels != output {
            // All supported shapes have a single strip at this transition.
            ensure!(grid.pixels() * channels <= STRIP_ELEMS, "split shortcut");
            push(
                &format!("{name}.shortcut"),
                "decoder.upsamples.3",
                grid,
                [channels, output, 1],
                whole,
            );
        }
        channels = output;
    }
    push(
        "decoder.head.2",
        "decoder.head.1",
        grid,
        [96, 3, 3],
        [96, 1, 1],
    );
    Ok(result)
}

impl Layer {
    fn strips(&self) -> Vec<(Range<usize>, Range<usize>)> {
        let [channels, halo, scale] = self.strip;
        let count = (self.grid.pixels() * channels).div_ceil(STRIP_ELEMS).max(1);
        let h = self.grid.height / scale;
        let step = h.div_ceil(count).max(halo);
        (0..h)
            .step_by(step)
            .map(|a| {
                let b = h.min(a + step);
                let stored = a.saturating_sub(halo) * scale..h.min(b + halo) * scale;
                (stored, a * scale..b * scale)
            })
            .collect()
    }

    fn native_stripe(&self, owned: &Range<usize>) -> usize {
        let [c, n, r] = self.shape;
        let scale = self.strip[2];
        let grid = Grid {
            width: self.grid.width / scale,
            height: self.grid.height / scale,
        };
        let (stripe, split) = grid.order(&self.prefix, r, c, n, scale == 2);
        if owned.start * self.grid.width >= split {
            32
        } else {
            stripe
        }
    }
}

fn call_key(name: &str, call: usize) -> String {
    if call == 1 {
        name.into()
    } else {
        format!("{name}.call{call}")
    }
}

fn tensor(
    root: &Path,
    nodes: &Value,
    name: &str,
    call: usize,
    grid: Grid,
    c: usize,
) -> Result<Vec<u16>> {
    // Build file names only from the static network schedule, never from
    // arbitrary JSON paths. tools/check_sage_vae.py checks the raw SHA-256s.
    let key = call_key(name, call);
    let node = &nodes[&key];
    let words = grid.pixels() * c;
    ensure!(
        node["name"] == name
            && node["call"] == call
            && node["layout"] == "HWC"
            && node["dtype"] == "bfloat16"
            && node["shape"] == json!([grid.height, grid.width, c])
            && node["bytes"] == words * 2
            && node["file"] == format!("{key}.bin"),
        "expected original HWC BF16 tensor {key}, use trace_sage_vae.py --save '*'"
    );
    crate::sage::bf(root, &key, words).with_context(|| format!("reading {key}"))
}

fn aligned(layer: &Layer, stored: &Range<usize>) -> Result<(Grid, usize)> {
    let Grid { width, height } = layer.grid;
    ensure!(
        width.is_multiple_of(8) && !stored.is_empty() && stored.end <= height,
        "invalid strip"
    );
    // Preserve the whole-image Lt row schedule, including the last partial
    // M tile. A smaller isolated tail can pick a different GEMM reduction
    // even without split-K. Zero rows outside the captured strip reproduce
    // its zero exterior. Compare every stored row, including both halos.
    let (top, rows) = if layer.shape[1] == 3 {
        ensure!(width.is_multiple_of(16), "invalid RGB tile width");
        (0, stored.len().next_multiple_of(8))
    } else {
        let period = TILE / (1usize << width.trailing_zeros().min(TILE.trailing_zeros()));
        let start = stored.start / period * period;
        let end = height.min(stored.end.next_multiple_of(period));
        (stored.start - start, end - start)
    };
    let launch = Grid {
        width,
        height: rows,
    };
    ensure!(
        launch.pixels() <= 1024 * 1024
            && launch.pixels().is_multiple_of(64)
            && (launch.pixels() * layer.shape[1]).is_multiple_of(256),
        "invalid padded strip"
    );
    Ok((launch, top))
}

fn differences(
    actual: &[u16],
    expected: &[u16],
    owned: Range<usize>,
    width: usize,
    n: usize,
) -> Result<Value> {
    ensure!(actual.len() == expected.len(), "output length mismatch");
    let mut mismatches = 0usize;
    let mut owned_mismatches = 0usize;
    let mut maximum = 0f32;
    let mut first = None;
    for (i, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        if got != want {
            let row = i / n / width;
            let diff = (bf16::from_bits(got).to_f32() - bf16::from_bits(want).to_f32()).abs();
            ensure!(diff.is_finite(), "non-finite output at {i}");
            maximum = maximum.max(diff);
            mismatches += 1;
            owned_mismatches += usize::from(owned.contains(&row));
            first.get_or_insert([row, i / n % width, i % n]);
        }
    }
    Ok(
        json!({"mismatches":mismatches, "owned_mismatches":owned_mismatches,
              "max_abs":maximum, "first_local_hwc":first}),
    )
}

fn replay(
    decoder: &mut Decoder,
    root: &Path,
    nodes: &Value,
    layer: &Layer,
    call: usize,
    stored: Range<usize>,
    owned: Range<usize>,
) -> Result<bool> {
    let [c, n, r] = layer.shape;
    let width = layer.grid.width;
    let grid = Grid {
        width,
        height: stored.len(),
    };
    let (launch, top) = aligned(layer, &stored)?;
    let mut input = tensor(root, nodes, &layer.input, call, grid, c)?;
    let expected = tensor(root, nodes, &layer.prefix, call, grid, n)?;
    input.resize(launch.pixels() * c, 0);
    input.rotate_right(top * width * c);
    let x = decoder.stream.clone_htod(&input)?;
    drop(input);
    let mut trials = Vec::new();
    let mut exact = Vec::new();
    let fixed = r == 1 || c == 16 || n == 3;
    let native = layer.native_stripe(&owned);
    let roi = owned.start - stored.start..owned.end - stored.start;
    let mut tried = Vec::new();
    for stripe in [native, 32, 64, 16, 128, c, 8, 192] {
        if tried.contains(&stripe) || !c.is_multiple_of(stripe) || (fixed && stripe != c) {
            continue;
        }
        // Always compare both main orders where supported. If neither
        // explains the strip, retain evidence for every other viable order.
        if !matches!(stripe, 32 | 64) && !exact.is_empty() {
            break;
        }
        ensure!(stripe.is_multiple_of(8), "unaligned channel stripe");
        tried.push(stripe);
        let y = decoder.conv_with_stripe(&x, &layer.prefix, launch, false, Some(stripe), None)?;
        ensure!(
            y.len() == launch.pixels() * n,
            "unexpected convolution length"
        );
        let actual = decoder.stream.clone_dtoh(&y)?;
        let offset = top * width * n;
        let mut stats = differences(
            &actual[offset..offset + expected.len()],
            &expected,
            roi.clone(),
            width,
            n,
        )?;
        if stats["mismatches"] == 0 {
            exact.push(stripe);
        }
        stats["stripe"] = json!(stripe);
        trials.push(stats);
    }
    println!(
        "{}",
        json!({
            "scope":SCOPE, "name":layer.prefix, "call":call, "input":call_key(&layer.input, call),
            "output":call_key(&layer.prefix, call), "height":grid.height, "width":width,
            "shape_cnr":layer.shape, "stored_rows":[stored.start,stored.end],
            "owned_rows":[owned.start,owned.end], "leading_rows":top, "padded_rows":launch.height-grid.height,
            "elements":expected.len(), "native_stripe":native, "native_exact":exact.contains(&native),
            "exact_stripes":exact, "trials":trials,
        })
    );
    Ok(!exact.is_empty())
}

pub(in crate::sage) fn run(stream: &Arc<CudaStream>, root: &Path) -> Result<()> {
    let manifest: Value = serde_json::from_slice(&fs::read(root.join("manifest.json"))?)?;
    let nodes = &manifest["nodes"];
    let runtime = &manifest["runtime"];
    ensure!(
        runtime["engine"] == "Anima"
            && runtime["profile"] == "default"
            && runtime["sm"] == json!([8, 9])
            && runtime["precision"]["vae"]["torch.bfloat16"] == 126892531,
        "expected a Forge default SM89 Wan trace"
    );
    let [height, width, 3] =
        serde_json::from_value::<[usize; 3]>(nodes["decoder"]["shape"].clone())?
    else {
        anyhow::bail!("expected three output channels")
    };
    let plan = layers(Grid::latent(width, height)?)?;
    let model = Weights::open(Path::new(
        runtime["models"][2].as_str().context("missing VAE path")?,
    ))?;
    let lt = Session::new(stream)?;
    let module = stream.context().load_module(crate::sage::aux_ptx(true)?)?;
    let mut decoder = Decoder::new(stream, model, module, Capture::default(), &lt)?;
    let mut calls = 0usize;
    let mut unmatched = 0usize;
    for layer in &plan {
        for (index, (stored, owned)) in layer.strips().into_iter().enumerate() {
            if !replay(&mut decoder, root, nodes, layer, index + 1, stored, owned)
                .with_context(|| format!("{} call {}", layer.prefix, index + 1))?
            {
                unmatched += 1;
            }
            calls += 1;
        }
    }
    let recorded = nodes
        .as_object()
        .context("missing nodes")?
        .values()
        .filter(|node| matches!(node["op"].as_str(), Some("Conv2d" | "CausalConv3d")))
        .count();
    ensure!(
        calls == recorded,
        "expected {calls} convolution records, got {recorded}"
    );
    println!(
        "{}",
        json!({"scope":SCOPE,"summary":true,"resolution":[width,height],
        "layers":plan.len(),"calls":calls,"unmatched":unmatched,"end_to_end":false})
    );
    ensure!(unmatched == 0, "{unmatched} strips have no exact order");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_decoder_strips_cover_the_original_rows_once() -> Result<()> {
        for (w, h, count) in [
            (512, 512, 47),
            (768, 768, 73),
            (1024, 1024, 105),
            (832, 1216, 105),
            (1216, 832, 105),
        ] {
            let plan = layers(Grid::latent(w, h)?)?;
            assert_eq!(plan.len(), 37);
            let mut calls = 0;
            for layer in &plan {
                let mut next = 0;
                for (stored, owned) in layer.strips() {
                    assert_eq!(next, owned.start);
                    assert!(
                        !owned.is_empty()
                            && stored.start <= owned.start
                            && owned.end <= stored.end
                            && stored.end <= layer.grid.height
                    );
                    next = owned.end;
                    let grid = Grid {
                        width: layer.grid.width,
                        height: stored.len(),
                    };
                    let (padded, top) = aligned(layer, &stored)?;
                    assert_eq!(grid.width, padded.width);
                    assert!(top + grid.height <= padded.height);
                    if layer.shape[1] == 3 {
                        assert_eq!(top, 0);
                        assert_eq!(padded.height % 8, 0);
                    } else {
                        let start = stored.start - top;
                        assert_eq!(start * grid.width % TILE, 0);
                        let end = start + padded.height;
                        assert!(end <= layer.grid.height);
                        assert!(
                            end == layer.grid.height || (end * grid.width).is_multiple_of(TILE)
                        );
                    }
                    calls += 1;
                }
                assert_eq!(next, layer.grid.height);
            }
            assert_eq!(calls, count);
        }
        Ok(())
    }

    #[test]
    fn halo_only_error_is_still_a_mismatch() -> Result<()> {
        let diff = differences(&[0, 0, 0, 0, 0, 1], &[0; 6], 0..2, 2, 1)?;
        assert_eq!(diff["mismatches"], 1);
        assert_eq!(diff["owned_mismatches"], 0);
        assert_eq!(diff["first_local_hwc"], json!([2, 1, 0]));
        Ok(())
    }
}
