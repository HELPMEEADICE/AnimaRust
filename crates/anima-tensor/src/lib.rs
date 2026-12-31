use anyhow::Result;
use half::f16;

/// Row-major f32 buffers, except Gemm's second operand (row-major half).
#[derive(Clone, Copy, Debug)]
pub enum Op {
    /// X[m,k] @ W[n,k].T
    Gemm { m:usize, n:usize, k:usize },
    /// X + alpha * Y[i % width]
    Add { width:usize, alpha:f32 },
    /// X + Y * Z[2*width+i%width]
    Gate { width:usize },
    /// X * sigmoid(X)
    Silu,
    /// X * sigmoid(X) * Y
    Swiglu,
    /// Exact Gaussian error linear unit
    Gelu,
    /// rmsnorm(X) * Y, contiguous width, epsilon inside sqrt
    Rms { width:usize, eps:f32 },
    /// Layer norm X, eps=1e-6, then *(1+Y[width..]) + Y[..width]
    Ada { width:usize },
    /// X[seq,heads,dim] rotate_half (split halves), Y[seq,dim] = cat(cos,sin)
    Rope { heads:usize, dim:usize },
    /// Q,K,V [seq, heads, dim], GQA k/v heads=kv, scale=1/sqrt(dim)
    Attention { q:usize, k:usize, heads:usize, kv:usize, dim:usize, causal:bool },
    /// X[h,w,c] nearest upsample by factor (1 or 2) then 3x3 im2col padding=1.
    /// Return [h*factor,w*factor,3,3,c] in row-major order.
    Im2Col { h:usize,w:usize,c:usize,factor:usize },
    /// X[rows,stride] -> X[:,start..start+width]
    Slice { stride:usize,start:usize,width:usize },
}

pub trait Backend {
    type Buf: Clone;
    fn upload(&self, data:&[f32]) -> Result<Self::Buf>;
    fn weight(&self, data:&[f16]) -> Result<Self::Buf>;
    fn read(&self, buf:&Self::Buf, len:usize) -> Result<Vec<f32>>;
    fn run(&self, op:Op, args:&[&Self::Buf], len:usize) -> Result<Self::Buf>;
    fn sync(&self) -> Result<()>;
    /// Currently allocated and high-water bytes tracked by the runtime.
    fn memory(&self) -> (u64,u64);
}
