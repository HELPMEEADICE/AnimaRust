extern "C" __global__ void round_half(const float *x,float *y,unsigned len) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<len)y[i]=half_round(x[i]);
}
extern "C" __global__ void packed_gelu(const float *x,unsigned short *y,unsigned len) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=len)return;
    float v=half_round(x[i]);
    y[i]=half_bits(.5f*v*(1.f+erff(v*.7071067811865475f)));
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
// Warp-local Flash-style SDPA. A 16 x T score tile stays in registers.
// Each group of four lanes owns two query rows. No sequence-squared buffer.
template<int D,int T> __device__ void mixed_attention(const float *q,const float *k,
        const float *v,float *out,int M,int N,int heads,int padding=0) {
    int warp=4*blockIdx.x+threadIdx.x/32, first=16*(warp/heads);
    if(first>=M)return;
    int x=(threadIdx.x%32)/4, y=threadIdx.x%4;
    int base=first+x, stride=heads*D, head=(warp%heads)*D;
    int qo=blockIdx.z*M*stride+head,ko=blockIdx.z*(N+padding)*stride+head;
    q+=qo;k+=ko;v+=ko;out+=qo;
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
                mma16(score[j],a,b,c,d,loadpair(k,col,N,stride,lane),loadpair(k,col,N,stride,lane+8));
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
            mx[r]=m; sum[r]=__fmul_rn(sum[r],scale);
            #pragma unroll
            for(int j=0;j<D/8;j++){
                acc[j][2*r]*=scale;acc[j][2*r+1]*=scale;
            }
            #pragma unroll
            for(int group=0;group<T/8;group+=4){
                float p=0.f;
                #pragma unroll
                for(int j=group;j<group+4;j++){
                    #pragma unroll
                    for(int u=0;u<2;u++) {
                        float a=exp2f(score[j][2*r+u]-m);
                        score[j][2*r+u]=a;
                        p+=a;
                    }
                }
                p+=__shfl_xor_sync(0xffffffff,p,1);
                p+=__shfl_xor_sync(0xffffffff,p,2);
                sum[r]+=p;
            }
        }
        #pragma unroll
        for(int z=0;z<T/8;z+=2) {
            unsigned a=pair16(score[z][0],score[z][1]), b=pair16(score[z][2],score[z][3]);
            unsigned c=pair16(score[z+1][0],score[z+1][1]), d=pair16(score[z+1][2],score[z+1][3]);
            int pos=start+8*z+2*y;
            #pragma unroll
            for(int j=0;j<D/8;j++) {
                int col=j*8+x;
                unsigned e=pair16(pos<N?v[pos*stride+col]:0.f,pos+1<N?v[(pos+1)*stride+col]:0.f);
                unsigned f=pair16(pos+8<N?v[(pos+8)*stride+col]:0.f,pos+9<N?v[(pos+9)*stride+col]:0.f);
                mma16(acc[j],a,b,c,d,e,f);
            }
        }
    }
    #pragma unroll
    for(int r=0;r<2;r++)if(base+r*8<M) {
        // All skipped scores are zero. The first such tile may raise
        // the maximum even when every live key scored below zero.
        if(padding){
            if(mx[r]<0){
                float scale=exp2f(mx[r]);
                sum[r]=__fmul_rn(sum[r],scale);
                mx[r]=0;
                #pragma unroll
                for(int j=0;j<D/8;j++){
                    acc[j][2*r]*=scale;acc[j][2*r+1]*=scale;
                }
            }
            float t=exp2f(-mx[r]),p=0.f;
            #pragma unroll
            for(int j=0;j<8;j++)p=__fadd_rn(p,t);
            p+=p;p+=p;
            for(int j=0;j<padding;j+=32)sum[r]+=p;
        }
        float inv=__frcp_rn(sum[r]);
        #pragma unroll
        for(int j=0;j<D/8;j++) {
            int off=(base+r*8)*stride+j*8+2*y;
            out[off]=half_round(acc[j][2*r]*inv);
            out[off+1]=half_round(acc[j][2*r+1]*inv);
        }
    }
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
