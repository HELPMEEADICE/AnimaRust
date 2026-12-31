// Preserve row_softmax's 256-thread reduction tree, lane order and division.
// For common key lengths, each lane retains the row fragment in registers
// until normalization. This needs one global read and one write per score.
template<int Items>
__device__ __forceinline__ void register_softmax(float *score) {
    __shared__ float scratch[8];
    int t = threadIdx.x;
    score += blockIdx.x * 256 * Items;
    float row[Items];
    float maximum = -3.402823e38f;
    #pragma unroll
    for (int i=0; i<Items; ++i) {
        row[i] = score[t + i * 256];
        maximum = fmaxf(maximum, row[i]);
    }
    #pragma unroll
    for (int d=16; d; d/=2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, d));
    if (t % 32 == 0) scratch[t / 32] = maximum;
    __syncthreads();
    maximum = scratch[t % 8];
    #pragma unroll
    for (int d=4; d; d/=2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, d));
    __syncthreads();
    float total = 0;
    #pragma unroll
    for (int i=0; i<Items; ++i) {
        row[i] = __expf(row[i]-maximum);
        total += row[i];
    }
    total = warp_sum(total);
    if (t % 32 == 0) scratch[t / 32] = total;
    __syncthreads();
    total = warp_sum(t % 32 < 8 ? scratch[t % 8] : 0.f);
    #pragma unroll
    for (int i=0; i<Items; ++i)
        score[t + i * 256] = row[i] / total;
}

#define REGISTER_SOFTMAX(K) extern "C" __global__ void softmax_##K(float *score, int) { register_softmax<K/256>(score); }
REGISTER_SOFTMAX(512)
REGISTER_SOFTMAX(1024)
REGISTER_SOFTMAX(2048)
REGISTER_SOFTMAX(4096)
