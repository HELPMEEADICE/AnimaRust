use super::*;

/// Packed signed bytes in row-major order. Multiply output channel i by scales[i].
/// For ConvRot, rotate each consecutive group of input features before the GEMM.
pub struct Int8<'a> {
    pub data: &'a [u8],
    pub scales: Vec<f32>,
    pub group: usize,
}

/// Raw row-major FP8 bytes. Each element is multiplied by its output row's
/// scale. The format is E4M3FN unless `e5m2` is true.
pub struct Fp8<'a> {
    pub data: &'a [u8],
    pub scales: Vec<f32>,
    pub e5m2: bool,
}

impl Weights {
    /// Return a borrowed packed matrix. Non-matrices and non-FP8 tensors are
    /// not candidates for this GEMM path.
    pub fn packed_fp8(&self, name: &str) -> Result<Option<Fp8<'_>>> {
        let t = self.tensor(name)?;
        if !matches!(t.dtype, Dtype::F8_E4M3 | Dtype::F8_E5M2) || t.shape.len() != 2 {
            return Ok(None);
        }
        Ok(Some(self.fp8_view(name, t)?))
    }

    fn fp8_view(&self, name: &str, t: &Tensor) -> Result<Fp8<'_>> {
        let data = self.raw(name)?;
        ensure!(!data.is_empty(), "{name}: empty fp8 tensor");
        let rows = t.shape.first().copied().unwrap_or(1);
        let e5m2 = t.dtype == Dtype::F8_E5M2;
        let prefix = name.strip_suffix(".weight").unwrap_or(name);
        let desc = format!("{prefix}.comfy_quant");
        if let Some(q) = self.tensors.get(&desc) {
            ensure!(
                q.bytes.len() <= 65536 && q.dtype == Dtype::U8 && q.block.is_none(),
                "{name}: invalid comfy_quant descriptor"
            );
            let info: Value = serde_json::from_slice(self.raw(&desc)?)
                .with_context(|| format!("{name}: malformed comfy_quant descriptor"))?;
            let expected = if e5m2 { "float8_e5m2" } else { "float8_e4m3fn" };
            ensure!(
                info["format"] == expected,
                "{name}: expected {expected}, got {}",
                info["format"]
            );
            for (key, val) in info.as_object().context("expected FP8 descriptor object")? {
                match key.as_str() {
                    "format" => (),
                    "full_precision_matrix_mult" if val.is_boolean() => (),
                    "params" if val.as_object().is_some_and(|p| p.is_empty()) => (),
                    _ => bail!("{name}: unsupported FP8 descriptor field {key}"),
                }
            }
        }
        for suffix in [
            "input_scale",
            "pre_quant_scale",
            "weight_scale_2",
            "weight_scale_inv",
        ] {
            ensure!(
                !self.tensors.contains_key(&format!("{prefix}.{suffix}")),
                "{name}: unsupported FP8 transform {suffix}"
            );
        }
        ensure!(
            !(self.tensors.contains_key(&format!("{prefix}.weight_scale"))
                && self.tensors.contains_key(&format!("{prefix}.scale_weight"))),
            "{name}: ambiguous FP8 weight scale"
        );
        Ok(Fp8 {
            data,
            scales: self.scales(name, rows, false)?,
            e5m2,
        })
    }

    fn scales(&self, name: &str, rows: usize, required: bool) -> Result<Vec<f32>> {
        for scale in [
            format!("{name}_scale"),
            name.replace(".weight", ".scale_weight"),
        ] {
            if scale == name || !self.tensors.contains_key(&scale) {
                continue;
            }
            let t = self.tensor(&scale)?;
            ensure!(
                matches!(t.dtype, Dtype::F32 | Dtype::F16 | Dtype::BF16),
                "{name}: invalid scale dtype {}",
                t.dtype
            );
            ensure!(
                t.shape.iter().product::<usize>() == 1 || t.shape == [rows] || t.shape == [rows, 1],
                "{name}: unsupported scale shape {:?}",
                t.shape
            );
            let mut s = self.f32(&scale)?;
            ensure!(s.iter().all(|v| v.is_finite()), "{name}: invalid scale");
            s.resize(rows, s[0]);
            return Ok(s);
        }
        ensure!(!required, "{name}: missing weight scale");
        Ok(vec![1.; rows])
    }

    pub fn int8(&self, name: &str) -> Result<Option<Int8<'_>>> {
        let t = self.tensor(name)?;
        if t.dtype != Dtype::I8 {
            return Ok(None);
        }
        let [rows, cols] = t.shape[..] else {
            bail!("{name}: expected int8 matrix")
        };
        ensure!(rows > 0 && cols > 0, "{name}: empty int8 matrix");
        let prefix = name
            .strip_suffix(".weight")
            .context("int8 tensor outside a linear layer")?;
        ensure!(
            !(self.tensors.contains_key(&format!("{prefix}.weight_scale"))
                && self.tensors.contains_key(&format!("{prefix}.scale_weight"))),
            "{name}: ambiguous INT8 weight scale"
        );
        let conf = format!("{prefix}.comfy_quant");
        let mut group = 0usize;
        if self.tensors.contains_key(&conf) {
            let meta = self.raw(&conf)?;
            ensure!(
                meta.len() <= 65536 && self.tensor(&conf)?.dtype == Dtype::U8,
                "{name}: invalid comfy_quant descriptor"
            );
            let info: Value = serde_json::from_slice(meta)
                .with_context(|| format!("{name}: malformed comfy_quant descriptor"))?;
            ensure!(
                info["format"] == "int8_tensorwise",
                "{name}: unsupported format {}",
                info["format"]
            );
            // Forge accepts both flat and nested parameters. A malformed value
            // must never silently disable rotation or select the default group.
            ensure!(
                info.get("params").is_none_or(Value::is_object),
                "{name}: expected INT8 params object"
            );
            let param = |key: &str| info.get(key).or_else(|| info["params"].get(key));
            let rotate = match param("convrot") {
                None => false,
                Some(Value::Bool(value)) => *value,
                _ => bail!("{name}: expected boolean convrot"),
            };
            let size = match param("convrot_groupsize") {
                None => 256,
                Some(value) => value
                    .as_u64()
                    .with_context(|| format!("{name}: expected integer convrot_groupsize"))?,
            };
            if rotate {
                group = size.try_into()?;
                ensure!(
                    group >= 4
                        && group.is_power_of_two()
                        && group.ilog2().is_multiple_of(2)
                        && cols % group == 0,
                    "{name}: invalid ConvRot group {group}"
                );
            }
        }
        Ok(Some(Int8 {
            data: self.raw(name)?,
            scales: self.scales(name, rows, true)?,
            group,
        }))
    }

    pub(super) fn fp8(&self, name: &str) -> Result<Vec<f32>> {
        let Fp8 { data, scales, e5m2 } = self.fp8_view(name, self.tensor(name)?)?;
        let rows = scales.len();
        let lut: [f32; 256] = std::array::from_fn(|x| {
            if e5m2 {
                f16::from_bits((x as u16) << 8).to_f32()
            } else {
                e4m3(x as u8)
            }
        });
        let mut out = Vec::with_capacity(data.len());
        for (row, scale) in data.chunks_exact(data.len() / rows).zip(scales) {
            out.extend(row.iter().map(|&x| lut[x as usize] * scale));
        }
        Ok(out)
    }
}

// E4M3FN uses exponent 15 for finite numbers, except mantissa 7.
fn e4m3(x: u8) -> f32 {
    let e = (x >> 3) & 15;
    let m = x & 7;
    let magnitude = match (e, m) {
        (0, _) => m as f32 / 512.,
        (15, 7) => f32::NAN,
        _ => (8 + m) as f32 * 2.0_f32.powi(e as i32 - 10),
    };
    if x & 128 == 0 { magnitude } else { -magnitude }
}

impl Int8<'_> {
    pub(super) fn decode(self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.data.len());
        for (row, scale) in self
            .data
            .chunks_exact(self.data.len() / self.scales.len())
            .zip(self.scales)
        {
            let first = out.len();
            out.extend(row.iter().map(|&x| x as i8 as f32));
            if self.group != 0 {
                for group in out[first..].chunks_exact_mut(self.group) {
                    hadamard(group);
                }
            }
            let factor = scale / (self.group.max(1) as f32).sqrt();
            for val in &mut out[first..] {
                *val *= factor;
            }
        }
        out
    }
}

// Unnormalized Kronecker product of the regular H4 (negative anti-diagonal).
// This symmetric transform is its own inverse after division by sqrt(group).
fn hadamard(group: &mut [f32]) {
    let mut stride = 1;
    while stride < group.len() {
        for tile in group.chunks_exact_mut(4 * stride) {
            for i in 0..stride {
                let (a, b, c, d) = (
                    tile[i],
                    tile[i + stride],
                    tile[i + stride * 2],
                    tile[i + stride * 3],
                );
                let sum = a + b + c + d;
                tile[i] = sum - 2. * d;
                tile[i + stride] = sum - 2. * c;
                tile[i + stride * 2] = sum - 2. * b;
                tile[i + stride * 3] = sum - 2. * a;
            }
        }
        stride *= 4;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp8_boundaries() {
        assert_eq!(e4m3(1), 1. / 512.);
        assert_eq!(e4m3(0xb8), -1.);
        assert_eq!(e4m3(126), 448.);
        assert!(e4m3(127).is_nan());
    }

    #[test]
    fn convrot_inverse() {
        let mut vals: Vec<_> = (-128..128).map(|i| i as f32).collect();
        let expected = vals.clone();
        hadamard(&mut vals);
        hadamard(&mut vals);
        for (x, y) in vals.iter().zip(expected) {
            assert_eq!(x / 256., y);
        }
        let quant = Int8 {
            data: &[1, 2, 3, 4, 255, 0, 0, 0],
            scales: vec![1., 2.],
            group: 4,
        };
        assert_eq!(quant.decode(), [1., 2., 3., 4., -1., -1., -1., 1.]);
    }
}
