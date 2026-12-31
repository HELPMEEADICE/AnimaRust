// GGML packed row-major matrices. Block lengths are even, so the fp16
// metadata remains naturally aligned even for 34- and 210-byte blocks.
__device__ __forceinline__ float ggml_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ unsigned short ggml_f16(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float ggml_read(const unsigned char *w, unsigned i, unsigned ty) {
    if (ty == 8) {
        const unsigned char *b = w + i / 32 * 34;
        float d = ggml_f32(*(const unsigned short*)b);
        return d * (signed char)b[2 + i % 32];
    }
    const unsigned elem = i % 256;
    if (ty == 14) {
        const unsigned char *b = w + i / 256 * 210;
        unsigned lo = (b[elem / 128 * 64 + elem % 64] >> (elem / 64 % 2 * 4)) & 15;
        unsigned hi = (b[128 + elem / 128 * 32 + elem % 32] >> (elem / 32 % 4 * 2)) & 3;
        int q = int(lo | (hi << 4)) - 32;
        float d = ggml_f32(*(const unsigned short*)(b + 208));
        return d * (signed char)b[192 + elem / 16] * q;
    }
    const unsigned char *b = w + i / 256 * (ty == 12 ? 144 : 176);
    const unsigned char *sc = b + 4;
    const unsigned char *low = b + (ty == 12 ? 16 : 48);
    unsigned g = elem / 32;
    unsigned lane = elem % 32;
    int s = g < 4 ? sc[g] & 63 : (sc[g+4] & 15) | ((sc[g-4] >> 6) << 4);
    int m = g < 4 ? sc[g+4] & 63 : (sc[g+4] >> 4) | ((sc[g] >> 6) << 4);
    int q = (low[g / 2 * 32 + lane] >> (g % 2 * 4)) & 15;
    if (ty == 13) q |= ((b[16 + lane] >> g) & 1) << 4;
    const unsigned short *h = (const unsigned short*)b;
    return ggml_f32(h[0]) * s * q - ggml_f32(h[1]) * m;
}

extern "C" __global__ void ggml_unpack(const unsigned char *w, unsigned short *out,
                                        unsigned len, unsigned ty) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len) out[i] = ggml_f16(ggml_read(w, i, ty));
}

// Time/AdaLN projections are matrix-vector operations. Fuse unpack with
// the dot product, rounding both operands to half as in the batched GEMM.
extern "C" __global__ void ggml_gemv(const float *x, const unsigned char *w,
                                      float *out, unsigned n, unsigned k, unsigned ty) {
    unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= n) return;
    unsigned lane = threadIdx.x % 32;
    float sum = 0.f;
    for (unsigned j = lane; j < k; j += 32) {
        float a = ggml_f32(ggml_f16(x[j]));
        float b = ggml_f32(ggml_f16(ggml_read(w, row * k + j, ty)));
        sum += a * b;
    }
    sum = warp_sum(sum);
    if (lane == 0) out[row] = sum;
}
