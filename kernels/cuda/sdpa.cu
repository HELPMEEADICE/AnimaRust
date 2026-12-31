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
__device__ __forceinline__ void collect(float *dst,float *temp){
 #pragma unroll
 for(int i=0;i<4;i++){dst[i]=__fadd_rn(dst[i],temp[i]);temp[i]=0.f;}
}

__device__ __forceinline__ void products(float *z,Split a,Split b,Split c,Split d,Split p,Split q){
 tensor(z,a.lo,b.lo,c.lo,d.lo,p.hi,q.hi);
 tensor(z,a.hi,b.hi,c.hi,d.hi,p.lo,q.lo);
 tensor(z,a.hi,b.hi,c.hi,d.hi,p.hi,q.hi);
}
// One warp owns 16 queries. T is the number of keys in a tile. G groups
// adjacent score fragments so they reuse the same split queries. P groups
// adjacent output fragments so they reuse the same split probabilities.
// The k loop must preserve the original collect points at 8, 40, 72, ...
template<int D,int T,int G,int P> __device__ __forceinline__ void sdpa(const float *q,const float *k,const float *v,float *o,int M,int N,int heads,float (*tiles)[16][D+4]){
 static_assert(T%32==0 && T%(8*G)==0 && D%(8*P)==0, "Invalid SDPA tile");
 int local=threadIdx.x/32, warp=4*blockIdx.x+local;
 int x=(threadIdx.x%32)>>2,y=threadIdx.x&3;
 int row=16*(warp/heads)+x,offset=(warp%heads)*D;
 if(row-x>=M)return;
 auto &w=tiles[local];
 int stride=heads*D;
 q+=offset;o+=offset;k+=offset;v+=offset;
 float sums[2]={0.f,0.f},maxima[2]={-__int_as_float(0x7f800000),-__int_as_float(0x7f800000)};
 float z[D/8][4]={};
 // Short keys are a single padded tile. No change in reduction order.
 const int limit=T<D?T:N;
 for(int start=0;start<limit;start+=T){

  #pragma unroll 1
  for(int j=0;j<T;j+=8*G){
   float part[G][4]={},score[G][4]={};
   #pragma unroll 2
   for(int kk=0;kk<D;kk+=8){
    int h=kk+y;
    Split a(row<M?q[row*stride+h]:0.f),b(row+8<M?q[(row+8)*stride+h]:0.f);
    Split c(row<M?q[row*stride+h+4]:0.f),d(row+8<M?q[(row+8)*stride+h+4]:0.f);
    #pragma unroll
    for(int i=0;i<G;i++){
     int col=start+j+i*8+x,ki=col*stride+h;
     products(part[i],a,b,c,d,Split(col<N?k[ki]:0.f),Split(col<N?k[ki+4]:0.f));
     if((kk&31)==0)collect(score[i],part[i]);
    }
   }
   #pragma unroll
   for(int i=0;i<G;i++){
    collect(score[i],part[i]);
    #pragma unroll
    for(int t=0;t<4;t++){
     int col=j+i*8+2*y+t%2;
     float a=__fmul_rn(score[i][t],D==64?0.125f:0.08838834764831845f);
     w[x+8*(t/2)][col]=start+col<N?__fmul_rn(a,1.4426950408889634f):-__int_as_float(0x7f800000);
    }
   }
  }
  __syncwarp();
  #pragma unroll
  for(int r=0;r<2;r++){
   float *ww=w[x+8*r];
   float mx=maxima[r];
   #pragma unroll
   for(int j=0;j<T;j+=8){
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
   for(int j=0;j<T;j+=32){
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
  for(int j=0;j<D/8;j+=P){
   float part[P][4]={};
   #pragma unroll 2
   for(int kk=0;kk<T;kk+=8){
    int c=kk+y,pos=start+c;
    Split f(w[x][c]),g(w[x+8][c]),r(w[x][c+4]),s(w[x+8][c+4]);
    #pragma unroll
    for(int i=0;i<P;i++){
     int vi=pos*stride+(j+i)*8+x;
     products(part[i],f,g,r,s,Split(pos<N?v[vi]:0.f),Split(pos+4<N?v[vi+4*stride]:0.f));
     if((kk&31)==0)collect(z[j+i],part[i]);
    }
   }
   #pragma unroll
   for(int i=0;i<P;i++)collect(z[j+i],part[i]);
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

// Four key fragments reuse the same query. A tile shorter than the head
// dimension is only used when it covers the entire key sequence.
extern "C" __global__ void sdpa64(const float*q,const float*k,const float*v,float*o,int M,int N,int heads){
 __shared__ float tiles[4][16][68];
 sdpa<64,64,4,4>(q,k,v,o,M,N,heads,tiles);
}
extern "C" __global__ void sdpa128(const float*q,const float*k,const float*v,float*o,int M,int N,int heads){
 __shared__ float tiles[4][16][132];
 if(N<=32)sdpa<128,32,4,4>(q,k,v,o,M,N,heads,tiles);
 else sdpa<128,128,4,8>(q,k,v,o,M,N,heads,tiles);
}
#endif
