//! Little-endian GGUF v2/v3. Byte offsets are relative to the aligned end of
//! the tensor directory and dimensions are listed from fastest to slowest.
use super::*;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlBlock {
    Q8_0 = 8,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
}

impl GgmlBlock {
    pub fn name(self) -> &'static str {
        match self {
            Self::Q8_0 => "Q8_0",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
        }
    }

    pub fn elements(self) -> usize {
        if self == Self::Q8_0 { 32 } else { 256 }
    }

    pub fn bytes(self) -> usize {
        match self {
            Self::Q8_0 => 34,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
        }
    }

    pub(super) fn decode(self, data: &[u8]) -> Vec<f32> {
        let mut out = Vec::with_capacity(data.len() / self.bytes() * self.elements());
        for b in data.chunks_exact(self.bytes()) {
            let h = |i: usize| f16::from_le_bytes([b[i], b[i + 1]]).to_f32();
            match self {
                Self::Q8_0 => {
                    let d = h(0);
                    out.extend(b[2..].iter().map(|&x| x as i8 as f32 * d));
                }
                Self::Q4K | Self::Q5K => {
                    let s = &b[4..16];
                    let low = &b[b.len() - 128..];
                    for g in 0..8 {
                        let (scale, min) = if g < 4 {
                            (s[g] & 63, s[g + 4] & 63)
                        } else {
                            (
                                (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4),
                                (s[g + 4] >> 4) | ((s[g] >> 6) << 4),
                            )
                        };
                        let d = h(0) * scale as f32;
                        let m = h(2) * min as f32;
                        for lane in 0..32 {
                            let lo = (low[g / 2 * 32 + lane] >> (g % 2 * 4)) & 15;
                            let hi = if self == Self::Q5K {
                                ((b[16 + lane] >> g) & 1) << 4
                            } else {
                                0
                            };
                            out.push(d * (lo | hi) as f32 - m);
                        }
                    }
                }
                Self::Q6K => {
                    for i in 0..256 {
                        let lo = (b[i / 128 * 64 + i % 64] >> (i / 64 % 2 * 4)) & 15;
                        let hi = (b[128 + i / 128 * 32 + i % 32] >> (i / 32 % 4 * 2)) & 3;
                        let q = (lo | (hi << 4)) as i8 - 32;
                        let scale = b[192 + i / 16] as i8;
                        out.push(h(208) * scale as f32 * q as f32);
                    }
                }
            }
        }
        out
    }
}

struct Header<'a>(&'a [u8]);

impl<'a> Header<'a> {
    fn read(&mut self, n: usize) -> Result<&'a [u8]> {
        let (data, rest) = self
            .0
            .split_at_checked(n)
            .context("truncated GGUF directory")?;
        self.0 = rest;
        Ok(data)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read(4)?.try_into()?))
    }

    fn size(&mut self) -> Result<usize> {
        Ok(u64::from_le_bytes(self.read(8)?.try_into()?).try_into()?)
    }

    fn str(&mut self) -> Result<&'a str> {
        let n = self.size()?;
        Ok(std::str::from_utf8(self.read(n)?)?)
    }

    fn skip(&mut self, ty: u32, depth: u32) -> Result<()> {
        ensure!(depth <= 8, "nested GGUF metadata exceeds depth limit");
        match ty {
            0 | 1 | 7 => {
                self.read(1)?;
            }
            2 | 3 => {
                self.read(2)?;
            }
            4..=6 => {
                self.read(4)?;
            }
            8 => {
                self.str()?;
            }
            9 => {
                let ty = self.u32()?;
                let len = self.size()?;
                ensure!(len <= self.0.len(), "truncated GGUF array");
                for _ in 0..len {
                    self.skip(ty, depth + 1)?;
                }
            }
            10..=12 => {
                self.read(8)?;
            }
            _ => bail!("unknown GGUF metadata type {ty}"),
        }
        Ok(())
    }
}

fn elements(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |n, &x| {
        n.checked_mul(x)
            .filter(|v| *v > 0)
            .context("invalid GGUF dimensions")
    })
}

pub(super) fn parse(file: &[u8]) -> Result<BTreeMap<String, Tensor>> {
    let mut h = Header(&file[4..]);
    ensure!(
        matches!(h.u32()?, 2 | 3),
        "expected little-endian GGUF v2/v3"
    );
    let count = h.size()?;
    let metadata = h.size()?;
    ensure!(
        count > 0 && count <= file.len() / 24 && metadata <= file.len() / 12,
        "invalid GGUF entry count"
    );
    let mut alignment = 32usize;
    let mut original = BTreeMap::new();
    for _ in 0..metadata {
        let name = h.str()?;
        let ty = h.u32()?;
        if name == "general.alignment" {
            ensure!(ty == 4, "invalid GGUF alignment type");
            alignment = h.u32()? as usize;
            ensure!(
                alignment > 0 && alignment.is_multiple_of(8),
                "invalid GGUF alignment"
            );
        } else if let Some(key) = name.strip_prefix("comfy.gguf.orig_shape.") {
            ensure!(
                ty == 9 && h.u32()? == 5,
                "original dimensions must be an INT32 array"
            );
            let rank = h.size()?;
            ensure!(rank <= 8, "invalid original tensor rank");
            let mut dims = Vec::with_capacity(rank);
            for _ in 0..rank {
                let x = h.u32()?;
                ensure!(x <= i32::MAX as u32, "negative original dimension");
                dims.push(x as usize);
            }
            original.insert(key, dims);
        } else {
            h.skip(ty, 0)?;
        }
    }
    let mut catalog = BTreeMap::new();
    for _ in 0..count {
        let name = h.str()?;
        let rank = h.u32()? as usize;
        ensure!(
            rank <= 8 && (1..=4096).contains(&name.len()),
            "invalid GGUF tensor entry"
        );
        let mut dims = Vec::with_capacity(rank);
        for _ in 0..rank {
            dims.push(h.size()?);
        }
        let numel = elements(&dims)?;
        let (dtype, block) = match h.u32()? {
            0 => (Dtype::F32, None),
            1 => (Dtype::F16, None),
            30 => (Dtype::BF16, None),
            8 => (Dtype::U8, Some(GgmlBlock::Q8_0)),
            12 => (Dtype::U8, Some(GgmlBlock::Q4K)),
            13 => (Dtype::U8, Some(GgmlBlock::Q5K)),
            14 => (Dtype::U8, Some(GgmlBlock::Q6K)),
            ty => bail!("{name}: unsupported GGML tensor type {ty}"),
        };
        let size = if let Some(b) = block {
            ensure!(
                dims.first().is_some_and(|n| n.is_multiple_of(b.elements())),
                "{name}: row length incompatible with {}",
                b.name()
            );
            (numel / b.elements()).checked_mul(b.bytes())
        } else {
            numel.checked_mul(dtype.bitsize() / 8)
        }
        .context("GGUF tensor size overflow")?;
        dims.reverse();
        if let Some(orig) = original.remove(name) {
            ensure!(
                elements(&orig)? == numel,
                "{name}: original shape changes size"
            );
            dims = orig;
        }
        let offset = h.size()?;
        ensure!(
            offset.is_multiple_of(alignment),
            "{name}: unaligned GGUF tensor offset"
        );
        let end = offset
            .checked_add(size)
            .context("GGUF tensor offset overflow")?;
        let tensor = Tensor {
            dtype,
            block,
            shape: dims,
            bytes: offset..end,
        };
        ensure!(
            catalog.insert(canonical(name), tensor).is_none(),
            "{name}: duplicate GGUF tensor key"
        );
    }
    let header_len = file.len() - h.0.len();
    let start = header_len
        .checked_next_multiple_of(alignment)
        .context("GGUF alignment overflow")?;
    let data_len = file
        .len()
        .checked_sub(start)
        .context("truncated GGUF payload")?;
    let mut tensors = catalog.values_mut().collect::<Vec<_>>();
    tensors.sort_unstable_by_key(|t| t.bytes.start);
    let mut end = 0;
    for t in tensors {
        ensure!(
            t.bytes.start >= end && t.bytes.end <= data_len,
            "overlapping or truncated GGUF tensor"
        );
        end = t.bytes.end;
        t.bytes = t.bytes.start + start..t.bytes.end + start;
    }
    restore_video_convolutions(&mut catalog)?;
    Ok(catalog)
}

/// sd.cpp folds the two channel axes of 5-D video convolutions into a
/// single dimension to fit GGML's four-axis limit. The output bias provides
/// the missing factor. Normal image convolutions already have that axis.
fn restore_video_convolutions(catalog: &mut BTreeMap<String, Tensor>) -> Result<()> {
    if !matches!(
        catalog.get("conv2.weight").map(|t| t.shape.as_slice()),
        Some([256, 1, 1, 1])
    ) || !matches!(
        catalog
            .get("decoder.conv1.weight")
            .map(|t| t.shape.as_slice()),
        Some([6144, 3, 3, 3])
    ) {
        return Ok(());
    }
    let mut restored = Vec::new();
    for (name, t) in catalog.iter() {
        let Some(p) = name.strip_suffix(".weight") else {
            continue;
        };
        if !(matches!(p, "conv1" | "conv2")
            || p.starts_with("encoder.")
            || p.starts_with("decoder."))
        {
            continue;
        }
        let [oi, time, h, w] = t.shape[..] else {
            continue;
        };
        let Some([out]) = catalog
            .get(&format!("{p}.bias"))
            .map(|t| t.shape.as_slice())
        else {
            continue;
        };
        if oi == *out {
            continue;
        }
        ensure!(
            *out > 0 && oi.is_multiple_of(*out) && matches!(time, 1 | 3) && h == w,
            "{name}: cannot recover video convolution channels"
        );
        restored.push((name.clone(), vec![*out, oi / out, time, h, w]));
    }
    for (key, shape) in restored {
        catalog
            .get_mut(&key)
            .context("missing VAE convolution")?
            .shape = shape;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gguf_quant_reference() {
        // Independently evaluated with Python gguf 0.19.0 dequantize and a
        // position-weighted sum to catch incorrect sub-block permutations.
        use GgmlBlock::*;
        for (kind, expected) in [
            (Q8_0, -5.3125),
            (Q4K, 30828.21875),
            (Q5K, 64937.09375),
            (Q6K, 1008.046875),
        ] {
            let mut data: Vec<_> = (0..kind.bytes()).map(|i| (i * 77 + 31) as u8).collect();
            let offset = if kind == Q6K { 208 } else { 0 };
            data[offset..offset + 2].copy_from_slice(&[0, 28]);
            if matches!(kind, Q4K | Q5K) {
                data[2..4].copy_from_slice(&[0, 24]);
            }
            let decoded = kind.decode(&data);
            let sum: f64 = decoded
                .iter()
                .enumerate()
                .map(|(i, &v)| (i + 1) as f64 * v as f64)
                .sum();
            assert_eq!(sum, expected, "{}", kind.name());
        }
    }

    #[test]
    fn invalid_payload_ranges() {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(b"a");
        b.extend(1u32.to_le_bytes());
        b.extend(32u64.to_le_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.resize(64 + 34, 0);
        for n in 4..b.len() {
            assert!(parse(&b[..n]).is_err());
        }
        assert!(parse(&b).is_ok());
        b[49..57].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(parse(&b).is_err());
    }
}
