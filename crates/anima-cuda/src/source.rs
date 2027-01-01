pub const SOURCE: &str = concat!(
    include_str!("../../../kernels/cuda/inference.cu"),
    "\n",
    include_str!("../../../kernels/cuda/ggml.cu"),
    "\n",
    include_str!("../../../kernels/cuda/attention.cu"),
    "\n",
    include_str!("../../../kernels/cuda/normalization.cu"),
    "\n",
    include_str!("../../../kernels/cuda/text.cu"),
    "\n",
    include_str!("../../../kernels/cuda/sdpa.cu"),
    "\n",
    include_str!("../../../kernels/cuda/mixed.cu")
);
