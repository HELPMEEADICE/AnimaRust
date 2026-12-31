// Compensated FP32 attention for Ampere+. Split each operand into a
// truncated high part and a rounded residual. Accumulate lo*hi, hi*lo,
// hi*hi with FP32 accumulators. See docs/sdpa.md for accuracy checks.
#if __CUDA_ARCH__ >= 800
struct Split {
  unsigned hi, lo;
  __device__ __forceinline__ Split(float x) {
    hi=__float_as_uint(x)&0xffffe000u;
    lo=(__float_as_uint(x-__uint_as_float(hi))+4096u)&0xffffe000u;
  }
};
__device__ __forceinline__ void tensor(float *o, unsigned a0,unsigned a1,unsigned a2,unsigned a3,unsigned b0,unsigned b1){
 asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
 : "+f"(o[0]),"+f"(o[1]),"+f"(o[2]),"+f"(o[3])
 : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
__device__ __forceinline__ void full(float *o,float a0,float a1,float a2,float a3,float b0,float b1){
 Split p(a0),q(a1),r(a2),s(a3),t(b0),u(b1);
 tensor(o,p.lo,q.lo,r.lo,s.lo,t.hi,u.hi);
 tensor(o,p.hi,q.hi,r.hi,s.hi,t.lo,u.lo);
 tensor(o,p.hi,q.hi,r.hi,s.hi,t.hi,u.hi);
}
__device__ __forceinline__ void collect(float *dst,float *temp){
 #pragma unroll
 for(int i=0;i<4;i++){dst[i]=__fadd_rn(dst[i],temp[i]);temp[i]=0.f;}
}
// One warp streams D-key tiles for 16 queries. Rows contain packed heads.
template<int D> __device__ __forceinline__ void sdpa(const float *q,const float *k,const float *v,float *o,int M,int N,int heads){
 __shared__ float tiles[4][16][D+4];
 int local=threadIdx.x/32, warp=4*blockIdx.x+local;
 int x=(threadIdx.x%32)>>2,y=threadIdx.x&3;
 int row=16*(warp/heads)+x,offset=(warp%heads)*D;
 if(row-x>=M)return;
 auto &w=tiles[local];
 int stride=heads*D;
 q+=offset;o+=offset;k+=offset;v+=offset;
 float sums[2]={0.f,0.f},maxima[2]={-__int_as_float(0x7f800000),-__int_as_float(0x7f800000)};
 float z[D/8][4]={};
 for(int start=0;start<N;start+=D){
  #pragma unroll 1
  for(int j=0;j<D;j+=8){
   float part[4]={},score[4]={};
   int col=start+j+x;
   #pragma unroll 1
   for(int kk=0;kk<D;kk+=8){
    int h=kk+y;
    full(part,row<M?q[row*stride+h]:0.f,row+8<M?q[(row+8)*stride+h]:0.f,
       row<M?q[row*stride+h+4]:0.f,row+8<M?q[(row+8)*stride+h+4]:0.f,
       col<N?k[col*stride+h]:0.f,col<N?k[col*stride+h+4]:0.f);
    if((kk&31)==0)collect(score,part);
   }
   collect(score,part);
   #pragma unroll
   for(int t=0;t<4;t++){
     int c=j+2*y+t%2;
     float a=__fmul_rn(score[t],D==64?0.125f:0.08838834764831845f);
     w[x+8*(t/2)][c]=start+c<N?__fmul_rn(a,1.4426950408889634f):-__int_as_float(0x7f800000);
   }
  }
  __syncwarp();
  #pragma unroll
  for(int r=0;r<2;r++){
   float *ww=w[x+8*r];
   float mx=maxima[r];
   #pragma unroll
   for(int j=0;j<D;j+=8){
    mx=fmaxf(mx,ww[j+2*y]);
    mx=fmaxf(mx,ww[j+2*y+1]);
   }
   mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,1));
   mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,2));
   float scale=exp2f(maxima[r]-mx);
   maxima[r]=mx;
   sums[r]=__fmul_rn(sums[r],scale);
   #pragma unroll
   for(int j=0;j<D/8;j++){
    z[j][2*r]=__fmul_rn(z[j][2*r],scale);
    z[j][2*r+1]=__fmul_rn(z[j][2*r+1],scale);
   }
   #pragma unroll
   for(int j=0;j<D;j+=32){
    float p=0.f;
    #pragma unroll
    for(int m=0;m<4;m++){
     int c=j+8*m+2*y;
     float a=exp2f(ww[c]-mx),b=exp2f(ww[c+1]-mx);
     ww[c]=a;ww[c+1]=b;
     p=__fadd_rn(__fadd_rn(p,a),b);
    }
    p+=__shfl_xor_sync(0xffffffff,p,1);
    p+=__shfl_xor_sync(0xffffffff,p,2);
    sums[r]+=p;
   }
  }
  __syncwarp();
  #pragma unroll
  for(int j=0;j<D/8;j++){
   float a[4]={};
   #pragma unroll 1
   for(int kk=0;kk<D;kk+=8){
    int c=kk+y,offset=start+c;
    full(a,w[x][c],w[x+8][c],w[x][c+4],w[x+8][c+4],
      offset<N?v[offset*stride+j*8+x]:0.f,
      offset+4<N?v[(offset+4)*stride+j*8+x]:0.f);
    if((kk&31)==0)collect(z[j],a);
   }
   collect(z[j],a);
  }
  __syncwarp();
 }
 #pragma unroll
 for(int r=0;r<2;r++) if(row+8*r<M){
  float inv=__frcp_rn(sums[r]);
  #pragma unroll
  for(int j=0;j<D/8;j++){
   int off=(row+8*r)*stride+8*j+2*y;
   o[off]=z[j][2*r]*inv;o[off+1]=z[j][2*r+1]*inv;
  }
 }
}
extern "C" __global__ void sdpa64(const float*q,const float*k,const float*v,float*o,int M,int N,int heads){sdpa<64>(q,k,v,o,M,N,heads);}
extern "C" __global__ void sdpa128(const float*q,const float*k,const float*v,float*o,int M,int N,int heads){sdpa<128>(q,k,v,o,M,N,heads);}
#endif

