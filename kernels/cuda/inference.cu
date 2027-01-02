// No toolkit headers at runtime. Explicit RN rounding, including ties.
__device__ __forceinline__ unsigned short half_bits(float a) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0,%1;" : "=h"(h) : "f"(a));
    return h;
}
__device__ __forceinline__ float half_round(float a) {
    float b;
    asm("cvt.f32.f16 %0,%1;" : "=f"(b) : "h"(half_bits(a)));
    return b;
}
// NVRTC, no CUDA include path required. All activations are row major.
// Match the device scalar operations of the DPM++ 2M normal grid. The
// last update is a direct denoise and never takes the logarithm of zero.
extern "C" __global__ void dpm_coefficients(const float *grid,float *out,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float now=-logf(grid[i]), next=-logf(grid[i+1]), h=next-now;
    out[3*i]=expf(-next)/expf(-now);
    out[3*i+1]=-expm1f(-h);
    out[3*i+2]=i?1.f/(2.f*((now+logf(grid[i-1]))/h)):0.f;
}

extern "C" __global__ void pack(const float *x, unsigned short *y, unsigned len) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<len) asm("cvt.rn.f16.f32 %0, %1;" : "=h"(y[i]) : "f"(x[i]));
}
__device__ __forceinline__ float warp_sum(float a){
    #pragma unroll
    for(int d=16;d;d/=2) a+=__shfl_xor_sync(0xffffffff,a,d);
    return a;
}
extern "C" __global__ void point(const float *x,const float *y,const float *z,float *out,
    unsigned len,int op,int a,int b,int c,int d,int e,float f) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=len)return;
    switch(op){
    case 0:out[i]=x[i]+f*y[i%a];break;
    case 1:out[i]=x[i]+__fmul_rn(y[i],z[2*a+i%a]);break;
    case 2:out[i]=x[i]/(1.0f+expf(-x[i]));break;
    case 3:out[i]=x[i]/(1.0f+expf(-x[i]))*y[i];break;
    case 4:out[i]=0.5f*x[i]*(1.f+erff(x[i]*0.7071067811865475f));break;
    case 5:{
        int h=b/2, j=i%b, p=i/(a*b)*b+j%h;
        float u=x[i],v=j<h?-x[i+h]:x[i-h];
        float c0=y[p],s0=y[p+h];
        // The eager Qwen and adapter paths round both products before
        // adding. Retain fused split-half arithmetic for the precise path.
        out[i]=(b==64||c==1) ? __fmul_rn(u,c0)+__fmul_rn(v,s0) :
               (j<h?fmaf(u,c0,v*s0):fmaf(v,s0,u*c0));
        break;
    }
    case 6:{
        int channel=i%c, t=i/c, pos=t/9+e, w=b*d;
        int row=pos/w+t/3%3-1, col=pos%w+t%3-1;
        out[i]=(row<0||row>=a*d||col<0||col>=w)?0.f:x[(row/d*b+col/d)*c+channel];break;
    }
    case 7:out[i]=x[i/c*a+b+i%c];break;
    }
}
extern "C" __global__ void row_norm(const float *x,const float *w,float *out,
        int rows,int width,float eps,int ada){
    int row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if(row>=rows)return;
    int lane=threadIdx.x%32;
    x+=row*width; out+=row*width;
    float m=0.f,v=0.f;
    if(ada){
        for(int i=lane;i<width;i+=32)m+=x[i];
        m=warp_sum(m)/width;
    }
    for(int i=lane;i<width;i+=32){float u=x[i]-m;v+=u*u;}
    float s=rsqrtf(warp_sum(v)/width+eps);
    for(int i=lane;i<width;i+=32){
        float u=(x[i]-m)*s;
        if(ada==3)u=half_round(u);
        float scale=ada?1.f+w[i+width]:0.f;
        if(ada>=2)scale=half_round(scale);
        out[i]=ada?__fmul_rn(u,scale)+w[i]:u*w[i];
    }
}
// A warp holds a complete query and an online softmax accumulator. No S x S buffer.
template<int N> __device__ void attend(const float *q,const float *k,const float *v,
    float *out,int rows,int keys,int heads,int kv,int causal){
    int row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if(row>=rows)return;
    int lane=threadIdx.x%32;
    const int D=32*N;
    int base=row*D+lane,offset=(row%heads/(heads/kv))*D+lane;
    float query[N],acc[N];
    #pragma unroll
    for(int j=0;j<N;j++){query[j]=q[base+j*32];acc[j]=0.f;}
    int n=causal?row/heads+1:keys;
    float m=-3.402823e38f,l=0;
    for(int i=0;i<n;i++,offset+=kv*D){
        float dot=0;
        #pragma unroll
        for(int j=0;j<N;j++)dot+=query[j]*k[offset+j*32];
        dot=warp_sum(dot)*rsqrtf((float)D);
        float mx=fmaxf(m,dot),a=__expf(m-mx),b=__expf(dot-mx);
        l=l*a+b;
        #pragma unroll
        for(int j=0;j<N;j++)acc[j]=acc[j]*a+v[offset+j*32]*b;
        m=mx;
    }
    #pragma unroll
    for(int j=0;j<N;j++)out[base+j*32]=acc[j]/l;
}
#define ATTN(name,N) extern "C" __global__ void name(const float *q,const float *k,const float *v,float *out,int rows,int keys,int heads,int kv,int causal){attend<N>(q,k,v,out,rows,keys,heads,kv,causal);}
ATTN(attn64,2)
ATTN(attn128,4)
ATTN(attn384,12)

extern "C" __global__ void dequant_i8(const signed char* w,const float* scales,unsigned short* out,unsigned len,unsigned k){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<len){
        float v=(float)w[i]*scales[i/k];
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out[i]) : "f"(v));
    }
}
// The byte representation stays resident. Only the currently active matrix
// needs a temporary half buffer. This also works on pre-Ada devices.
extern "C" __global__ void dequant_fp8(const unsigned char* w,const float* scales,
        unsigned short* out,unsigned len,unsigned k,unsigned e5m2) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=len) return;
    unsigned u=w[i], a=u&127;
    // Moving E4M3's exponent and mantissa to half leaves a bias delta of 8.
    // The same factor handles subnormals, and exponent 15 is finite except NaN.
    unsigned short h=e5m2 ? u<<8 : ((u&128)<<8) | (a==127 ? 0x7e00 : a<<7);
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(h));
    value=(e5m2 ? value : value*256.0f)*scales[i/k];
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out[i]) : "f"(value));
}
extern "C" __global__ void convrot(const float* x,float* out){
    __shared__ float a[256];
    int i=threadIdx.x,base=blockIdx.x*256;
    a[i]=x[base+i];a[i+64]=x[base+i+64];a[i+128]=x[base+i+128];a[i+192]=x[base+i+192];
    #pragma unroll
    for(int s=1;s<256;s*=4){
        __syncthreads();
        int j=i/s*(4*s)+i%s;
        float p=a[j],q=a[j+s],r=a[j+2*s],t=a[j+3*s],v=p+q+r+t;
        a[j]=v-2*t;a[j+s]=v-2*r;a[j+2*s]=v-2*q;a[j+3*s]=v-2*p;
    }
    __syncthreads();
    for(int j=i;j<256;j+=64)out[base+j]=a[j]*0.0625f;
}
// Preserve BF16 payloads as the most significant bits of FP32. Four
// weights per thread, including signed zero and subnormal values.
extern "C" __global__ void text_bf16_f32(const uint2 *src, uint4 *dst, unsigned groups) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < groups) {
        uint2 a = src[i];
        dst[i] = make_uint4(a.x << 16, a.x & 0xffff0000u,
                            a.y << 16, a.y & 0xffff0000u);
    }
}
// Bit-exact staged BF16 -> FP32 -> FP16 on all supported architectures.
extern "C" __global__ void bf16_to_half(const unsigned short* x,unsigned short* y,unsigned n) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){
        float value=__uint_as_float(((unsigned)x[i])<<16);
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(y[i]) : "f"(value));
    }
}
extern "C" __global__ void row_softmax(float* score, int keys) {
    __shared__ float reduction[8];
    int t=threadIdx.x;
    score+=blockIdx.x*keys;
    float m=-3.402823e38f;
    for(int i=t;i<keys;i+=256)m=fmaxf(m,score[i]);
    for(int d=16;d;d/=2)m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,d));
    if((t%32)==0)reduction[t/32]=m;
    __syncthreads();
    m=reduction[t%8];
    for(int d=4;d;d/=2)m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,d));
    __syncthreads();
    float total=0;
    for(int i=t;i<keys;i+=256){
        float val=__expf(score[i]-m);
        score[i]=val;
        total+=val;
    }
    total=warp_sum(total);
    if(t%32==0)reduction[t/32]=total;
    __syncthreads();
    total=warp_sum(t%32<8?reduction[t%8]:0.f);
    for(int i=t;i<keys;i+=256)score[i]/=total;
}
