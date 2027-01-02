//! Column-major TN gives the transpose of X * W^T without materializing W^T.
use anyhow::{Result, ensure};
use cudarc::{
    cublaslt::{result as lt, sys::*},
    driver::{CudaSlice, CudaStream, DevicePtr, DevicePtrMut},
};
use std::sync::Arc;

macro_rules! descriptor {
    ($name:ident, $ty:ty, $release:ident) => {
        struct $name($ty);
        impl Drop for $name {
            fn drop(&mut self) {
                // SAFETY: this private descriptor is the unique owner of a
                // successfully created host object. Submission borrows have
                // ended and Lt does not retain host descriptors after enqueue.
                let _ = unsafe { lt::$release(self.0) };
            }
        }
    };
}
descriptor!(Handle, cublasLtHandle_t, destroy_handle);
descriptor!(Layout, cublasLtMatrixLayout_t, destroy_matrix_layout);
descriptor!(Desc, cublasLtMatmulDesc_t, destroy_matmul_desc);
descriptor!(Pref, cublasLtMatmulPreference_t, destroy_matmul_pref);

pub(super) struct Integer {
    handle: Handle,
    stream: Arc<CudaStream>,
}
impl Drop for Integer {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
    }
}
impl Integer {
    pub(super) fn new(stream: &Arc<CudaStream>) -> Result<Self> {
        // SAFETY: use only the trusted platform cuBLASLt library.
        ensure!(unsafe { is_culib_present() }, "cuBLASLt missing");
        Ok(Self {
            handle: Handle(lt::create_handle()?),
            stream: stream.clone(),
        })
    }
    pub(super) fn product(
        &mut self,
        x: &CudaSlice<u8>,
        w: &CudaSlice<u8>,
        y: &mut CudaSlice<i32>,
        [m, n, k]: [usize; 3],
    ) -> Result<()> {
        let stream = x.stream();
        ensure!(
            matches!(m, 1024 | 2048)
                && matches!(n, 2048 | 6144 | 8192)
                && matches!(k, 1024 | 2048 | 8192)
                && Arc::ptr_eq(stream, w.stream())
                && Arc::ptr_eq(stream, y.stream())
                && x.len() == m * k
                && w.len() == n * k
                && y.len() == m * n
        );
        ensure!(Arc::ptr_eq(stream, &self.stream));
        let h = &self.handle;
        let i8t = cudaDataType_t::CUDA_R_8I;
        let i32t = cudaDataType_t::CUDA_R_32I;
        let a = Layout(lt::create_matrix_layout(i8t, k as u64, n as u64, k as i64)?);
        let b = Layout(lt::create_matrix_layout(i8t, k as u64, m as u64, k as i64)?);
        let c = Layout(lt::create_matrix_layout(
            i32t, n as u64, m as u64, n as i64,
        )?);
        let d = Desc(lt::create_matmul_desc(
            cublasComputeType_t::CUBLAS_COMPUTE_32I,
            i32t,
        )?);
        let pref = Pref(lt::create_matmul_pref()?);
        let trans = cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T;
        let (xp, _x) = x.device_ptr(stream);
        let (wp, _w) = w.device_ptr(stream);
        let (yp, _y) = y.device_ptr_mut(stream);
        let (alpha, beta) = (1i32, 0i32);
        // SAFETY: typed host scalars and the operation enum match the Lt ABI.
        // Dimensions above are bounded multiples of 4. Driver allocations are
        // aligned, X/W read-only and C=D a distinct dense n*m I32 slice. Each
        // dot is bounded by 8192*128*128. No scratch pointer is accessed with
        // zero workspace. Device guards order reuse/drop on this single stream,
        // synchronized before releasing the handle. All descriptors outlive enqueue.
        unsafe {
            lt::set_matmul_desc_attribute(
                d.0,
                cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                (&raw const trans).cast(),
                size_of_val(&trans),
            )?;
            let chosen = lt::get_matmul_algo_heuristic(h.0, d.0, a.0, b.0, c.0, c.0, pref.0)?;
            ensure!(chosen.workspaceSize == 0);
            lt::matmul(
                h.0,
                d.0,
                (&raw const alpha).cast(),
                (&raw const beta).cast(),
                wp as *const _,
                a.0,
                xp as *const _,
                b.0,
                yp as *const _,
                c.0,
                yp as *mut _,
                c.0,
                &chosen.algo,
                std::ptr::null_mut(),
                0,
                stream.cu_stream().cast(),
            )?;
        }

        Ok(())
    }
}
