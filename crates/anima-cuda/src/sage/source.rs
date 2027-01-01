pub const BLOCK: &str = concat!(
    include_str!("../../../../kernels/cuda/inference.cu"),
    "\n",
    include_str!("../../../../kernels/cuda/normalization.cu"),
    "\n",
    include_str!("block.cu")
);
pub const VAE: &str = include_str!("vae.cu");
