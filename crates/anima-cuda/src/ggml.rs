use super::*;

impl Cuda {
    pub(super) fn ggml(
        &self,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f16>,
        y: &mut CudaSlice<f32>,
        op: Op,
    ) -> Result<()> {
        let Op::Ggml { m, n, k, ty } = op else {
            bail!("expected GGML operation")
        };
        let s = &self.stream;
        // SAFETY: run() has validated dimensions, packed block sizes and types.
        // GEMV launches four complete warps per block, one warp per output.
        // For a batch the temporary is fully initialized by unpack, consumed
        // by cuBLAS and freed in order on this stream.
        unsafe {
            if m == 1 {
                let f = self.module.load_function("ggml_gemv")?;
                let _event = self.measure("ggml_gemv", Some(op), 0)?;
                s.launch_builder(&f)
                    .arg(x)
                    .arg(w)
                    .arg(y)
                    .arg(&(n as u32))
                    .arg(&(k as u32))
                    .arg(&ty)
                    .launch(LaunchConfig {
                        grid_dim: (n.div_ceil(4) as u32, 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                return Ok(());
            }
            let mut tmp = self.stream_alloc::<f16>(n * k)?;
            let len = (n * k) as u32;
            let f = self.module.load_function("ggml_unpack")?;
            let unpack = self.measure("ggml_unpack", Some(op), 0)?;
            s.launch_builder(&f)
                .arg(w)
                .arg(&mut tmp)
                .arg(&len)
                .arg(&ty)
                .launch(LaunchConfig::for_num_elems(len))?;
            drop(unpack);
            self.gemm(x, &tmp, y, m as i32, n as i32, k as i32)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CUDA"]
    fn packed_weights() -> Result<()> {
        let gpu = Cuda::new(0)?;
        // Python gguf.dequantize, rounded to fp16 before computing the
        // position-weighted sums (see gguf_quant_reference in anima-loader).
        for (ty, bytes, k, expected) in [
            (8, 34, 32, -5.3125f32),
            (12, 144, 256, 30828.219),
            (13, 176, 256, 64936.7),
            (14, 210, 256, 1010.6328),
        ] {
            let mut raw = (0..bytes).map(|i| (i * 77 + 31) as u8).collect::<Vec<_>>();
            let offset = if ty == 14 { 208 } else { 0 };
            raw[offset..offset + 2].copy_from_slice(&[0, 28]);
            if matches!(ty, 12 | 13) {
                raw[2..4].copy_from_slice(&[0, 24]);
            }
            let n = 7;
            let packed = raw
                .repeat(n)
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f16::from_le_bytes(b))
                .collect::<Vec<_>>();
            let w = gpu.weight(&packed)?;
            for m in [1, 4] {
                let x = gpu.upload(&(0..m * k).map(|i| (i % k + 1) as f32).collect::<Vec<_>>())?;
                let y = gpu.run(Op::Ggml { m, n, k, ty }, &[&x, &w], m * n)?;
                for result in gpu.read(&y, m * n)? {
                    assert!(
                        (result - expected).abs() < 0.01,
                        "type {ty}, m={m}: expected {expected}, got {result}"
                    );
                }
            }
        }
        Ok(())
    }
}
