// Single-frame Wan decoder. All tensor storage is BF16, including the
// intermediate convolution result handed to bias_b by cuBLASLt.
using B = unsigned short;
__device__ __forceinline__ float value(B a) {
    return __uint_as_float(unsigned(a) << 16);
}
__device__ __forceinline__ B bits(float a) {
    B b;
    asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(b) : "f"(a));
    return b;
}
__device__ __forceinline__ float rounded(float x) { return value(bits(x)); }

// One block materializes one output pixel's 3x3 neighborhood. Only the
// final temporal plane of a causal convolution sees a nonzero input.
extern "C" __global__ void col_b(const uint4 *x, uint4 *out, int start,
                                int in_width, int in_height, int groups,
                                int up, int stripe) {
    int row = start + blockIdx.x;
    int width = in_width << up, height = in_height << up;
    int y = row / width, x0 = row % width;
    for (int j = threadIdx.x; j < 9 * groups; j += blockDim.x) {
        // Each strip of channels visits the nine taps in row order.
        int p = j / stripe % 9;
        int group = j / (9 * stripe) * stripe + j % stripe;
        int dy = y + p / 3 - 1, dx = x0 + p % 3 - 1;
        uint4 a = make_uint4(0, 0, 0, 0);
        if (unsigned(dy) < unsigned(height) && unsigned(dx) < unsigned(width)) {
            int pixel = (dy >> up) * in_width + (dx >> up);
            a = x[pixel * groups + group];
        }
        out[blockIdx.x * (9 * groups) + j] = a;
    }
}

extern "C" __global__ void bias_b(const B *x, const B *bias, B *y,
                                 int width, int offset) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    y[offset + i] = bits(value(x[i]) + value(bias[i % width]));
}

extern "C" __global__ void residual_b(const B *x, B *y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    y[i] = bits(value(y[i]) + value(x[i]));
}

// Width and offset are measured in 16-byte vectors. Keep the BF16
// convolution result and both post-convolution rounding points intact.
struct __align__(16) Wan8 { B v[8]; };
__device__ __forceinline__ Wan8 wan_add8(Wan8 a, Wan8 b) {
    Wan8 result;
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        result.v[j] = bits(value(a.v[j]) + value(b.v[j]));
    return result;
}
extern "C" __global__ void bias8_b(const Wan8 *x, const Wan8 *bias, Wan8 *y,
                                  int width, int offset) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    y[offset + i] = wan_add8(x[i], bias[i % width]);
}
extern "C" __global__ void residual8_b(const Wan8 *x, Wan8 *y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    y[i] = wan_add8(y[i], x[i]);
}

// Consume the owned skip in place. Expose the actual rounded intermediate
// to the trace without replaying the convolution or changing the sum.
extern "C" __global__ void bias_skip8_b(const Wan8 *x, const Wan8 *bias, Wan8 *skip,
                                       int width, int offset, Wan8 *trace) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    Wan8 post = wan_add8(x[i], bias[i % width]);
    if (trace) trace[offset + i] = post;
    skip[offset + i] = wan_add8(post, skip[offset + i]);
}

// F.normalize along C, multiply by sqrt(C), multiply by gamma. Each
// of the four eager operations in the BF16 trace has its own rounding.
extern "C" __global__ void wan_norm_b(const B *x, const B *gamma, B *y,
                                     int channels, int silu) {
    int lane = threadIdx.x % 16;
    int row = (blockIdx.x * 8 + threadIdx.x / 16) * channels;
    // Non-contiguous C reduction: four chains per y, then y=0+2 and
    // y=1+3. Two independent half warps handle adjacent pixels.
    float v0 = 0.f;
    for (int i = lane; i < channels; i += 16) {
        float v = value(x[row + i]);
        v0 = fmaf(v, v, v0);
    }
    float sum = v0 + __shfl_down_sync(0xffffffff, v0, 4, 16);
    sum += __shfl_down_sync(0xffffffff, v0, 8, 16);
    sum += __shfl_down_sync(0xffffffff, v0, 12, 16);
    sum += __shfl_xor_sync(0xffffffff, sum, 2, 16);
    sum += __shfl_xor_sync(0xffffffff, sum, 1, 16);
    sum = __shfl_sync(0xffffffff, sum, 0, 16);
    float denom = fmaxf(rounded(sqrtf(sum)), rounded(1.e-12f));
    float gain = sqrtf(float(channels));
    for (int i = lane; i < channels; i += 16) {
        float a = rounded(value(x[row + i]) / denom);
        a = rounded(rounded(a * gain) * value(gamma[i]));
        y[row + i] = bits(silu ? a / (1.f + expf(-a)) : a);
    }
}

__device__ __forceinline__ unsigned pair(B lo, B hi) {
    return unsigned(lo) | (unsigned(hi) << 16);
}
__device__ __forceinline__ unsigned load2(const B *p) {
    return *reinterpret_cast<const unsigned *>(p);
}
__device__ __forceinline__ void mma(float *acc, unsigned a0, unsigned a1,
                                    unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// First spatial convolution, HWC HxWx16 to HxWx384. Each warp
// holds a 16x32 output tile. Visit the nine taps in logical order, with
// no K remainder moved to the start and no im2col or bias scratch.
__device__ __forceinline__ void first_conv(const B *x, const B *w,
                                           const B *bias, B *out,
                                           int width, int height) {
    int lane = threadIdx.x & 31;
    int g = lane >> 2, k = (lane & 3) * 2;
    int row = 16 * blockIdx.x + g;
    int col = 128 * blockIdx.y + (threadIdx.x >> 5) * 32;
    float acc[4][4] = {};
    #pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
        unsigned a[4] = {};
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            int r = row + half * 8;
            int i = r / width + tap / 3 - 1, j = r % width + tap % 3 - 1;
            if (unsigned(i) < unsigned(height) && unsigned(j) < unsigned(width)) {
                const B *src = x + (i * width + j) * 16 + k;
                a[half] = load2(src);
                a[half+2] = load2(src + 8);
            }
        }
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            const B *b = w + ((col + n * 8 + g) * 9 + tap) * 16 + k;
            mma(acc[n], a[0], a[1], a[2], a[3], load2(b), load2(b + 8));
        }
    }
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        int c = col + n * 8 + k;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int channel = c + i % 2;
            out[(row + i / 2 * 8) * 384 + channel] =
                bits(rounded(acc[n][i]) + value(bias[channel]));
        }
    }
}

extern "C" __global__ void first_conv_b(const B *x, const B *w,
                                       const B *bias, B *out) {
    first_conv(x, w, bias, out, 64, 64);
}
extern "C" __global__ void first_conv_hw_b(const B *x, const B *w,
                                          const B *bias, B *out, int width, int height) {
    first_conv(x, w, bias, out, width, height);
}

// Wan output head, HxWx96 -> RGB. Reuse each input across the RGB
// filters and the 16x8 output tile. One extra word per pixel reduces bank
// conflicts between adjacent threads. The halo is zero outside the picture.
__device__ __forceinline__ void rgb(const B *x, const B *w, const B *bias,
                                    B *out, int width, int height) {
    __shared__ unsigned patch[10*18][49];
    int t = threadIdx.x;
    int top = 8 * blockIdx.y, left = 16 * blockIdx.x;
    for (int j = t; j < 10*18*48; j += 128) {
        int p = j / 48, c = j % 48;
        int i = top + p / 18 - 1, k = left + p % 18 - 1;
        patch[p][c] = unsigned(i) < unsigned(height) && unsigned(k) < unsigned(width)
                    ? load2(x + (i * width + k) * 96 + 2 * c) : 0;
    }
    __syncthreads();
    float z[3] = {};
    // The three-channel output is a sequence of scalar FP32 FMAs, not MMA.
    #pragma unroll 1
    for (int c = 0; c < 96; ++c) {
        #pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
            int p = (t / 16 + tap / 3) * 18 + t % 16 + tap % 3;
            float a = value(B(patch[p][c / 2] >> (16 * (c & 1))));
            #pragma unroll
            for (int f = 0; f < 3; ++f)
                z[f] = fmaf(a, value(w[(9 * f + tap) * 96 + c]), z[f]);
        }
    }
    int dst = (top + t / 16) * width + left + t % 16;
    #pragma unroll
    for (int f = 0; f < 3; ++f)
        out[3 * dst + f] = bits(rounded(z[f]) + value(bias[f]));
}

extern "C" __global__ void rgb_b(const B *x, const B *w, const B *bias, B *out) {
    rgb(x, w, bias, out, 512, 512);
}
extern "C" __global__ void rgb_hw_b(const B *x, const B *w, const B *bias, B *out) {
    rgb(x, w, bias, out, gridDim.x * 16, gridDim.y * 8);
}

// Reuse the consumed QKV allocation. Every CTA first snapshots 16 complete
// rows, then packs K and V in the lane order of the two MMA right operands.
// Each warp can subsequently read its full 16x8 BF16 operand as 32 uint2s.
extern "C" __global__ void wan_pack_qkv_b(B *qkv) {
    constexpr int pitch = 1152 + 8;
    __shared__ __align__(16) B src[16 * pitch];
    B *base = qkv + blockIdx.x * (16 * 1152);
    for (int i = threadIdx.x; i < 16 * 1152 / 8; i += blockDim.x) {
        int row = i / 144, col = (i % 144) * 8;
        *reinterpret_cast<uint4 *>(src + row * pitch + col) =
            *reinterpret_cast<const uint4 *>(base + i * 8);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 16 * 384 / 8; i += blockDim.x) {
        *reinterpret_cast<uint4 *>(base + i * 8) =
            *reinterpret_cast<const uint4 *>(src + (i / 48) * pitch + (i % 48) * 8);
    }
    for (int i = threadIdx.x; i < 16 * 384 / 4; i += blockDim.x) {
        int group = i / 32, r = (i % 32) / 4, t = (i % 4) * 2;
        const B *k = src + (group / 24 * 8 + r) * pitch + 384 + group % 24 * 16 + t;
        const B *v = src + t * pitch + 768 + group * 8 + r;
        reinterpret_cast<uint2 *>(base + 16 * 384)[i] =
            make_uint2(load2(k), load2(k + 8));
        reinterpret_cast<uint2 *>(base + 32 * 384)[i] =
            make_uint2(pair(v[0], v[pitch]), pair(v[8*pitch], v[9*pitch]));
    }
}

// One warp produces 16 queries x 128 output channels. Recompute QK for
// each third of D to avoid a full score matrix or FP32 partials in DRAM.
// K blocks follow the observed 128-key BF16 CUTLASS path, with FP32
// online maxima, denominator and output, and BF16 P for the PV product.
template<bool Dynamic, bool Packed = false>
__device__ __forceinline__ void spatial(const B *qkv, B *out) {
    const int rows = Dynamic ? gridDim.x * 64 : 4096;
    constexpr int stride = 3 * 384;
    int lane = threadIdx.x % 32;
    int r = lane / 4, t = 2 * (lane % 4);
    int row = 64 * blockIdx.x + 16 * (threadIdx.x / 32) + r;
    int col = blockIdx.y * 128;
    constexpr int q_stride = Packed ? 384 : stride;
    const B *q = qkv + (row - r) * stride + r * q_stride + t;
    float acc[16][4] = {};
    float peak[2] = {-1.e30f, -1.e30f}, denom[2] = {};
    constexpr float scale = 0.05103103630798288f;  // 1/sqrt(384)
    constexpr float log2e = 1.4426950408889634f;
    for (int tile = 0; tile < rows; tile += 128) {
        // The rectangular cases end with exactly 64 keys. The branch
        // guarding every MMA is warp-uniform. No extra input is allocated.
        const bool short_tile = Dynamic && tile + 128 > rows;
        const bool last = tile + 128 >= rows;
        const B *k = qkv + (tile + r) * stride + 384 + t;
        float p[16][4] = {};
        #pragma unroll 1
        for (int d = 0; d < 384; d += 16) {
            unsigned a = load2(q+d), b = load2(q+d+8*q_stride);
            unsigned c = load2(q+d+8), e = load2(q+d+8*q_stride+8);
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (j < 8 || !short_tile) {
                    if (Packed) {
                        const B *s = qkv + (tile + (j / 2) * 16) * stride
                                     + (16 + (j % 2) * 8) * 384 + d * 8;
                        uint2 kv = reinterpret_cast<const uint2 *>(s)[lane];
                        mma(p[j], a, b, c, e, kv.x, kv.y);
                    } else {
                        const B *s = k + j * 8 * stride + d;
                        mma(p[j], a, b, c, e, load2(s), load2(s+8));
                    }
                }
            }
        }
        // The 32x128 global-accumulator SDPA kernel scales scores in
        // two FP32 steps, then sums four independent 32-key stripes.
        float alpha[2], beta[2];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int u = 2 * h;
            float mx = peak[h];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                #pragma unroll
                for (int i = u; i < u + 2; ++i) {
                    p[j][i] = j >= 8 && short_tile ? __uint_as_float(0xff800000u)
                                                  : __fmul_rn(__fmul_rn(p[j][i], scale), log2e);
                    mx = fmaxf(mx, p[j][i]);
                }
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
            float rescale = exp2f(peak[h] - mx);
            peak[h] = mx;
            float total = __fmul_rn(denom[h], rescale);
            #pragma unroll
            for (int stripe = 0; stripe < 4; ++stripe) {
                float sum = 0.f;
                #pragma unroll
                for (int j = stripe * 4; j < stripe * 4 + 4; ++j) {
                    #pragma unroll
                    for (int i = u; i < u + 2; ++i) {
                        p[j][i] = exp2f(p[j][i] - mx);
                        sum += p[j][i];
                    }
                }
                sum += __shfl_xor_sync(0xffffffff, sum, 1);
                sum += __shfl_xor_sync(0xffffffff, sum, 2);
                total += sum;
            }
            denom[h] = total;
            alpha[h] = last ? 1.f / total : 1.f;
            beta[h] = alpha[h] * rescale;
        }
        // Each PV tile starts at zero. Apply the online renormalization
        // once after MMA, including the final reciprocal in both factors.
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            float partial[4] = {};
            #pragma unroll
            for (int j = 0; j < 16; j += 2) {
                if (j >= 8 && short_tile) continue;
                unsigned a = pair(bits(p[j][0]),bits(p[j][1]));
                unsigned b = pair(bits(p[j][2]),bits(p[j][3]));
                unsigned c = pair(bits(p[j+1][0]),bits(p[j+1][1]));
                unsigned e = pair(bits(p[j+1][2]),bits(p[j+1][3]));
                if (Packed) {
                    const B *s = qkv + (tile + 8*j) * stride + 32*384 + (col + 8*d)*16;
                    uint2 vv = reinterpret_cast<const uint2 *>(s)[lane];
                    mma(partial, a, b, c, e, vv.x, vv.y);
                } else {
                    const B *s = qkv + (tile + 8*j + t) * stride + 768 + col + r + 8*d;
                    mma(partial, a, b, c, e, pair(s[0],s[stride]), pair(s[8*stride],s[9*stride]));
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                acc[d][i] = !last
                    ? fmaf(beta[i/2], acc[d][i], partial[i])
                    : fmaf(alpha[i/2], partial[i], __fmul_rn(beta[i/2], acc[d][i]));
        }
    }
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            out[(row + (i/2)*8)*384 + col + d*8 + t + i%2] = bits(acc[d][i]);
    }
}

extern "C" __global__ void spatial_b(const B *qkv, B *out) {
    spatial<false>(qkv, out);
}
extern "C" __global__ void spatial_hw_b(const B *qkv, B *out) {
    spatial<true>(qkv, out);
}
extern "C" __global__ void spatial_packed_b(const B *qkv, B *out) {
    spatial<true, true>(qkv, out);
}
