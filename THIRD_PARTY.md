# 第三方组件

内置两份 gzip 压缩的 tokenizer JSON，来自本机 Forge 的 `backend/huggingface/circlestone-labs/Anima/tokenizer` 和 `tokenizer_2`。内容为 [Qwen3 系列](https://huggingface.co/Qwen/Qwen3-0.6B-Base) 和 [T5 系列](https://huggingface.co/google-t5/t5-base) 使用的词表、分词与特殊词元配置。保存时仅进行了无损压缩。相关上游按 Apache 2.0 提供，附 [许可文本](licenses/Apache-2.0.txt)。

引擎依赖版本由 Cargo.lock 固定。分发包的 licenses 目录附依赖所带许可和通知。驱动、cuBLAS、NVRTC、模型权重和 LoRA 由用户本机提供。模型各自的使用和分发条件适用于相应文件。实验参考使用用户安装的 Forge 实现，源码与模型均不捆绑进推理程序。

CPU 正态随机流采用 Rust 改写的受限定义域多项式，基于 ATen 内置的 avx_mathfun.h（Giovanni Garberoglio，基于 Julien Pommier 的 sse_mathfun.h）。原始声明见 [zlib 许可](licenses/avx_mathfun.txt)。不需要链接 ATen。
