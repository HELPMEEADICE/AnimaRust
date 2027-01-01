extern "C" __global__ void round_half(const float *x,float *y,unsigned len) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<len)y[i]=half_round(x[i]);
}
extern "C" __global__ void half_add(const float *x,const float *bias,float *y,unsigned len,unsigned width) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<len) {
        unsigned j=width==len ? i : i%width;
        y[i]=half_round(half_round(x[i])+half_round(bias[j]));
    }
}
__device__ __forceinline__ unsigned short gelu_bits(float v) {
    return half_bits(.5f*v*(1.f+erff(v*.7071067811865475f)));
}
extern "C" __global__ void packed_gelu(const float *x,unsigned short *y,unsigned len) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<len)y[i]=gelu_bits(half_round(x[i]));
}
// The GEMM epilogue already rounded each accumulator once. Each thread
// exclusively owns one aligned pair of halves through the in-place update.
extern "C" __global__ void gelu_inplace(unsigned *words,unsigned count) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    unsigned bits=words[i];
    float a,b;
    asm("cvt.f32.f16 %0,%1;" : "=f"(a) : "h"((unsigned short)bits));
    asm("cvt.f32.f16 %0,%1;" : "=f"(b) : "h"((unsigned short)(bits>>16)));
    words[i]=unsigned(gelu_bits(a))|(unsigned(gelu_bits(b))<<16);
}
extern "C" __global__ void packed_col(const float *x,unsigned *y,unsigned pairs,
        int h,int w,int c,int factor,int offset) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=pairs)return;
    int t=i/(c/2),pos=t/9+offset,pitch=w*factor;
    int row=pos/pitch+t/3%3-1,col=pos%pitch+t%3-1;
    unsigned bits=0;
    if(row>=0&&row<h*factor&&col>=0&&col<pitch){
        int src=(row/factor*w+col/factor)*(c/2)+i%(c/2);
        float2 v=((const float2*)x)[src];
        bits=half_bits(v.x)|(unsigned(half_bits(v.y))<<16);
    }
    y[i]=bits;
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ unsigned pair16(float x,float y) {
    return half_bits(x)|(unsigned(half_bits(y))<<16);
}
__device__ __forceinline__ unsigned loadpair(const float* p,int row,int n,int stride,int col) {
    if(row>=n)return 0;
    float2 v=*(const float2*)(p+row*stride+col);
    return pair16(v.x,v.y);
}
__device__ __forceinline__ void mma16(float *o,unsigned a,unsigned b,unsigned c,unsigned d,
                                      unsigned e,unsigned f) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(o[0]),"+f"(o[1]),"+f"(o[2]),"+f"(o[3])
                 : "r"(a),"r"(b),"r"(c),"r"(d),"r"(e),"r"(f));
}
// Reorder an 8x128 K/V tile into the warp's mma operand order. K pairs
// adjacent channels, V pairs adjacent rows. Both tiles then load as 32
// consecutive words per warp, independent of the original head stride.
extern "C" __global__ void tile_kv128(const float*k,const float*v,
        unsigned*kt,unsigned*vt,int n,int heads){
    int g=blockIdx.x, i=threadIdx.x, d=4*(i%32), row=2*(i/32);
    int h=g/(n/8), r=8*(g%(n/8))+row;
    int off=((h/heads*n+r)*heads+h%heads)*128+d;
    float4 x=*(const float4*)(k+off), y=*(const float4*)(k+off+heads*128);
    float4 a=*(const float4*)(v+off), b=*(const float4*)(v+off+heads*128);
    int p=g*512+(d/8)*32;
    int j=p+4*row+(d%8)/2;
    kt[j]=pair16(x.x,x.y);kt[j+1]=pair16(x.z,x.w);
    kt[j+4]=pair16(y.x,y.y);kt[j+5]=pair16(y.z,y.w);
    j=p+4*(d%8)+row/2;
    vt[j]=pair16(a.x,b.x);vt[j+4]=pair16(a.y,b.y);
    vt[j+8]=pair16(a.z,b.z);vt[j+12]=pair16(a.w,b.w);
}
// Warp-local Flash-style SDPA. A 16 x T score tile stays in registers.
// Each group of four lanes owns two query rows. No sequence-squared buffer.
template<int D,int T,bool Tiled=false> __device__ void mixed_attention(const float *q,const float *k,
        const float *v,float *out,int M,int N,int heads,int padding=0) {
    int warp=4*blockIdx.x+threadIdx.x/32, first=16*(warp/heads);
    if(first>=M)return;
    int x=(threadIdx.x%32)/4, y=threadIdx.x%4;
    int base=first+x, stride=heads*D, head=(warp%heads)*D;
    int qo=blockIdx.z*M*stride+head,ko=blockIdx.z*(N+padding)*stride+head;
    q+=qo;out+=qo;
    int tile=(blockIdx.z*heads+warp%heads)*N*(D/2)+threadIdx.x%32;
    if(!Tiled){k+=ko;v+=ko;}
    const float neg=-__int_as_float(0x7f800000);
    float mx[2]={neg,neg}, sum[2]={};
    float acc[D/8][4]={};
    for(int start=0;start<N;start+=T) {
        float score[T/8][4]={};
        #pragma unroll 1
        for(int z=0;z<D;z+=16) {
            int lane=z+2*y;
            unsigned a=loadpair(q,base,M,stride,lane);
            unsigned b=loadpair(q,base+8,M,stride,lane);
            unsigned c=loadpair(q,base,M,stride,lane+8);
            unsigned d=loadpair(q,base+8,M,stride,lane+8);
            #pragma unroll
            for(int j=0;j<T/8;j++) {
                int col=start+j*8+x;
                if(Tiled){
                    int off=tile+(start/8+j)*(D*4)+z*4;
                    mma16(score[j],a,b,c,d,((const unsigned*)k)[off],((const unsigned*)k)[off+32]);
                }else{
                    mma16(score[j],a,b,c,d,loadpair(k,col,N,stride,lane),loadpair(k,col,N,stride,lane+8));
                }
            }
        }
        #pragma unroll
        for(int r=0;r<2;r++) {
            float m=padding&&N==32?0.f:mx[r];
            #pragma unroll
            for(int j=0;j<T/8;j++){
                #pragma unroll
                for(int u=0;u<2;u++) {
                    float s=__fmul_rn(score[j][2*r+u],D==128?.08838834764831845f:.125f);
                    s=start+8*j+2*y+u<N ? __fmul_rn(s,1.4426950408889634f) : neg;
                    score[j][2*r+u]=s;m=fmaxf(m,s);
                }
            }
            m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,1));
            m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,2));
            float scale=exp2f(mx[r]-m);
            mx[r]=m;
            #pragma unroll
            for(int j=0;j<D/8;j++){
                acc[j][2*r]*=scale;acc[j][2*r+1]*=scale;
            }
            // One denominator per MMA lane until the end of the row.
            // Match the 64-key cuDNN tile: accumulate 16 exponents, then
            // rescale the previous partial and add this tile in one FMA.
            float p=0.f;
            #pragma unroll
            for(int j=0;j<T/8;j++){
                #pragma unroll
                for(int u=0;u<2;u++) {
                    float a=exp2f(score[j][2*r+u]-m);
                    score[j][2*r+u]=a;
                    p=__fadd_rn(p,a);
                }
            }
            if(T==32){
                // The second half of this tile contains logical zero keys.
                float a=exp2f(-m);
                #pragma unroll
                for(int j=0;j<8;j++)p=__fadd_rn(p,a);
            }
            sum[r]=__fmaf_rn(sum[r],scale,p);
        }
        #pragma unroll
        for(int z=0;z<T/8;z+=2) {
            unsigned a=pair16(score[z][0],score[z][1]), b=pair16(score[z][2],score[z][3]);
            unsigned c=pair16(score[z+1][0],score[z+1][1]), d=pair16(score[z+1][2],score[z+1][3]);
            int pos=start+8*z+2*y;
            #pragma unroll
            for(int j=0;j<D/8;j++) {
                int col=j*8+x;
                unsigned e,f;
                if(Tiled){
                    int off=tile+(start/8+z)*(D*4)+j*32;
                    e=((const unsigned*)v)[off];f=((const unsigned*)v)[off+D*4];
                }else{
                    e=pair16(pos<N?v[pos*stride+col]:0.f,pos+1<N?v[(pos+1)*stride+col]:0.f);
                    f=pair16(pos+8<N?v[(pos+8)*stride+col]:0.f,pos+9<N?v[(pos+9)*stride+col]:0.f);
                }
                mma16(acc[j],a,b,c,d,e,f);
            }
        }
    }
    #pragma unroll
    for(int r=0;r<2;r++) {
        if(padding){
            // The first skipped tile may raise a negative maximum.
            float scale=exp2f(fminf(mx[r],0.f));
            float t=exp2f(-fmaxf(mx[r],0.f)),p=0.f;
            #pragma unroll
            for(int j=0;j<16;j++)p=__fadd_rn(p,t);
            sum[r]=__fmaf_rn(sum[r],scale,p);
            #pragma unroll
            for(int j=0;j<D/8;j++){
                acc[j][2*r]*=scale;acc[j][2*r+1]*=scale;
            }
            // For T=32 one half tile of padding was already accounted for.
            for(int j=64;j<=padding-64;j+=64)sum[r]=__fadd_rn(sum[r],p);
        }
        float total=sum[r];
        total+=__shfl_xor_sync(0xffffffff,total,1);
        total+=__shfl_xor_sync(0xffffffff,total,2);
        if(base+r*8>=M)continue;
        float inv;
        asm("rcp.approx.f32 %0,%1;" : "=f"(inv) : "f"(total));
        #pragma unroll
        for(int j=0;j<D/8;j++) {
            int off=(base+r*8)*stride+j*8+2*y;
            out[off]=half_round(acc[j][2*r]*inv);
            out[off+1]=half_round(acc[j][2*r+1]*inv);
        }
    }
}
extern "C" __global__ void mixed_tiled128(const float*q,const float*k,const float*v,float*o,int m,int n,int h){
    mixed_attention<128,64,true>(q,k,v,o,m,n,h);
}
extern "C" __global__ void mixed64(const float*q,const float*k,const float*v,float*o,int m,int n,int h){
    mixed_attention<64,64>(q,k,v,o,m,n,h);
}
extern "C" __global__ void mixed128(const float*q,const float*k,const float*v,float*o,int m,int n,int h){
    mixed_attention<128,64>(q,k,v,o,m,n,h);
}
extern "C" __global__ void mixed_tail(const float*k,const float*v,int*extent,int stride){
    int i=32*stride+4*(blockIdx.x*blockDim.x+threadIdx.x);
    if(i>=512*stride)return;
    int index=blockIdx.z*512*stride+i;
    float4 a=*(const float4*)(k+index),b=*(const float4*)(v+index);
    bool nz=a.x!=0||a.y!=0||a.z!=0||a.w!=0||b.x!=0||b.y!=0||b.z!=0||b.w!=0;
    if(__any_sync(0xffffffff,nz)&&threadIdx.x%32==0)
        atomicMax(extent+blockIdx.z,i>=128*stride?512:128);
}
template<int D> __device__ void sparse_mixed(const float*q,const float*k,const float*v,float*o,int m,int h,const int*extent){
    int n=extent[blockIdx.z];
    if(!n)mixed_attention<D,32>(q,k,v,o,m,32,h,480);
    else mixed_attention<D,64>(q,k,v,o,m,n,h,512-n);
}
extern "C" __global__ void mixed_padded64(const float*q,const float*k,const float*v,float*o,int m,int h,const int*extent){
    sparse_mixed<64>(q,k,v,o,m,h,extent);
}
extern "C" __global__ void mixed_padded128(const float*q,const float*k,const float*v,float*o,int m,int h,const int*extent){
    sparse_mixed<128>(q,k,v,o,m,h,extent);
}
#endif
