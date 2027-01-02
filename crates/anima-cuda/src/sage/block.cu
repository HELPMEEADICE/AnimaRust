// SM89 inference kernels for two equal-sized CFG branches.
// BF16 tensors use their native bit layout. Arithmetic rounds at the same
// boundaries as the BF16 Forge model. The reduction helper comes from
// kernels/cuda/normalization.cu in the same translation unit.
using B = unsigned short;
__device__ __forceinline__ float expand_b(B v) {
    return __uint_as_float(unsigned(v) << 16);
}
__device__ __forceinline__ B round_b(float v) {
    B h;
    asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(h) : "f"(v));
    return h;
}

// Preserve the host packer's finite FP32 -> BF16 rounding, including
// subnormals, ties and signed zero. Negative CFG precedes positive CFG.
extern "C" __global__ void condition_b(const float *positive, const float *negative,
                                      B *out, unsigned *invalid) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned u = __float_as_uint((blockIdx.y ? positive : negative)[i]);
    if ((u & 0x7f800000u) == 0x7f800000u) atomicOr(invalid, 1u);
    out[blockIdx.y * (512 * 1024) + i] = B((u + 0x7fffu + ((u >> 16) & 1)) >> 16);
}

extern "C" __global__ void unary_b(B *x, int gelu) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float a=expand_b(x[i]);
    x[i]=round_b(gelu ? .5f*a*(1.f+erff(a*.7071067811865475f)) : a/(1.f+expf(-a)));
}

extern "C" __global__ void add_b(B *x, const B *global, int width) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    x[i]=round_b(expand_b(x[i])+expand_b(global[i/width*6144+i%width]));
}

extern "C" __global__ void gate_b(B *x, const B *branch, const B *mod) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    // Each branch has M rows of 8 whole CTAs. No padded attention rows
    // survive the HND -> NHD conversion, including rectangular requests.
    int b=blockIdx.x>=gridDim.x/2;
    float gate=expand_b(mod[b*6144+4096+i%2048]);
    x[i]=round_b(fmaf(gate,expand_b(branch[i]),expand_b(x[i])));
}

extern "C" __global__ void ada_b(const B *x, const B *mod, B *norm, B *out, int width) {
    int row=blockIdx.x;
    int tid=threadIdx.x;
    x+=row*2048;
    mod+=(blockIdx.x>=gridDim.x/2)*width;
    out+=row*2048;
    float2 r=make_float2(0.f,0.f);
    int total=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        #pragma unroll
        for(int i=0;i<4;i++){
            float a=expand_b(x[j*512+tid*4+i]);
            float delta=a-r.x;
            ++total;
            r.x=fmaf(delta,1.f/total,r.x);
            r.y=fmaf(delta,a-r.x,r.y);
        }
    }
    float count=16.f;
    #pragma unroll
    for(int d=16;d;d/=2){
        float2 z=make_float2(__shfl_down_sync(0xffffffff,r.x,d),__shfl_down_sync(0xffffffff,r.y,d));
        r=combine_norm(r,z,count);
        count*=2.f;
    }
    __shared__ float2 sums[4];
    if(!(tid%32))sums[tid/32]=r;
    __syncthreads();
    if(!tid){
        float2 a=combine_norm(sums[0],sums[2],512.f);
        float2 b=combine_norm(sums[1],sums[3],512.f);
        sums[0]=combine_norm(a,b,1024.f);
    }
    __syncthreads();
    r=sums[0];
    float inv=rsqrtf(r.y/2048.f+1.e-6f);
    for(int i=tid;i<2048;i+=128){
        B y=round_b((expand_b(x[i])-r.x)*inv);
        if(norm) norm[row*2048+i]=y;
        float scale=expand_b(round_b(1.f+expand_b(mod[i+2048])));
        out[i]=round_b(fmaf(expand_b(y),scale,expand_b(mod[i])));
    }
}

// Cross-attention Q/K use Torch's contiguous groups of four. V requires
// only the layout change. Each warp owns one head at one token.
extern "C" __global__ void cross_b(const B *x, const B *gamma, B *out, int length, int normalize) {
    int j=blockIdx.x*4+threadIdx.x/32;
    int b=j/(16*length), head=j%16, row=j/16%length;
    int lane=threadIdx.x%32;
    x+=128*j;
    out+=((b*16+head)*length+row)*128;
    float sum=0.f;
    for(int i=0;i<4;i++){
        float v=expand_b(x[lane*4+i]);
        sum=fmaf(v,v,sum);
    }
    for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffff,sum,d);
    float inv=rsqrtf(__shfl_sync(0xffffffff,sum,0)/128.f+1.e-6f);
    for(int i=lane;i<128;i+=32) {
        out[i]=normalize ? round_b(expand_b(x[i])*inv*expand_b(gamma[i])) : x[i];
    }
}
extern "C" __global__ void time_b(float t, float *raw, B *time) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float phase=t*expf((-9.210340371976184f*(i%1024))/1024.f);
    float value=(i%2048>=1024)?sinf(phase):cosf(phase);
    raw[i]=value;
    time[i]=round_b(value);
}

extern "C" __global__ void time_norm_b(const B *x,const B *gamma,B *y){
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    int base=blockIdx.x*2048;
    float sum=0;
    for(int i=threadIdx.x*4;i<2048;i+=512){
        for(int j=0;j<4;j++){
            float a=expand_b(x[base+i+j]);
            sum=fmaf(a,a,sum);
        }
    }
    for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffff,sum,d);
    __shared__ float partial[4];
    if(!lane)partial[warp]=sum;
    __syncthreads();
    float total=(partial[0]+partial[2])+(partial[1]+partial[3]);
    float inv=rsqrtf(total/2048.f+1.e-6f);
    for(int i=threadIdx.x;i<2048;i+=128){
        y[base+i]=round_b(expand_b(x[base+i])*inv*expand_b(gamma[i]));
    }
}
