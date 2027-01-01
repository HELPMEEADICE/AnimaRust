// Torch math SDPA scales both operands before multiplication. For small
// grouped-query matrices use split-K dot products and contiguous value
// partitions, matching the FP32 batched GEMM reduction order on Ada.
template<int parts>
__device__ __forceinline__ float scaled_dot(const float* q,const float* k) {
    float sums[parts]={};
    const float scale=sqrtf(rsqrtf(128.f));
    #pragma unroll
    for(int i=0;i<128;i++)
        sums[i%parts]=fmaf(q[i]*scale,k[i]*scale,sums[i%parts]);
    float total=sums[0];
    #pragma unroll
    for(int i=1;i<parts;i++)total+=sums[i];
    return total;
}

extern "C" __global__ void causal_short(const float *q,const float *k,const float *v,
    float *out,int rows,int keys,int heads,int kv,int causal){
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(row>=rows)return;
    int lane=threadIdx.x%32, base=row*128, head=(row%heads)/(heads/kv);
    int stride=kv*128, n=row/heads+1;
    float score=-3.402823e38f;
    if(lane<n){
        const float* key=k+lane*stride+head*128;
        score=keys<=16?scaled_dot<16>(q+base,key):scaled_dot<1>(q+base,key);
    }
    float maximum=score;
    #pragma unroll
    for(int d=16;d;d/=2)maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffff,maximum,d));
    float a=expf(score-maximum);
    float p=a/warp_sum(a);
    float y[4]={};
    int tile=keys<=16?(keys+3)/4:keys;
    for(int start=0;start<n;start+=tile){
        float part[4]={};
        for(int i=start;i<min(n,start+tile);i++){
            float weight=__shfl_sync(0xffffffff,p,i);
            #pragma unroll
            for(int j=0;j<4;j++)part[j]=fmaf(weight,v[i*stride+head*128+lane+j*32],part[j]);
        }
        #pragma unroll
        for(int j=0;j<4;j++)y[j]+=part[j];
    }
    #pragma unroll
    for(int j=0;j<4;j++)out[base+lane+j*32]=y[j];
}

// Longer causal GQA. The dispatch bounds each row to 1024 keys and a
// block to four warps. Store a single row per warp, never a full QK matrix.
// The lane-local sum precedes the warp tree, as in persistent softmax.
extern "C" __global__ void causal_warp(const float *q,const float *k,const float *v,
    float *out,int rows,int keys,int heads,int kv,int causal) {
    __shared__ float scores[4][1024];
    int warp=threadIdx.x/32, lane=threadIdx.x%32;
    int row=blockIdx.x*4+warp;
    if(row>=rows)return;
    int base=row*128, stride=kv*128, off=(row%heads)/(heads/kv)*128;
    int n=row/heads+1;
    float *p=scores[warp];
    float mx=-3.402823e38f;
    for(int i=lane;i<n;i+=32) {
        float s=scaled_dot<1>(q+base,k+i*stride+off);
        mx=fmaxf(mx,s);
        p[i]=s;
    }
    #pragma unroll
    for(int d=16;d;d/=2)mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,d));
    float total=0.f;
    for(int i=lane;i<n;i+=32) {
        float e=expf(p[i]-mx);
        p[i]=e;
        total+=e;
    }
    total=warp_sum(total);
    for(int i=lane;i<n;i+=32)p[i]/=total;
    __syncwarp();
    float y[4]={};
    for(int i=0;i<n;i++){
        #pragma unroll
        for(int j=0;j<4;j++) y[j]=fmaf(p[i],v[i*stride+off+lane+j*32],y[j]);
    }
    #pragma unroll
    for(int j=0;j<4;j++)out[base+lane+j*32]=y[j];
}

extern "C" __global__ void text_angles(float *dst, unsigned count, int dim, float theta) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count/2)return;
    int h=dim/2, j=i%h, pos=i/h;
    // The adapter builds powers on the host before the FP32 reciprocal.
    float freq=1.f/(dim==64?(float)pow((double)theta,(double)j/h):powf(theta,(float)j/h));
    float a=pos*freq;
    dst[pos*dim+j]=cosf(a);
    dst[pos*dim+j+h]=sinf(a);
}

extern "C" __global__ void image_angles(const float* angles,float* table,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int index=(i/64)*128+i%64;
    table[index]=cosf(angles[i]);
    table[index+64]=sinf(angles[i]);
}

extern "C" __global__ void timestep(float t,float* table){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float phase=t*expf((-9.210340371976184f*i)/1024.f);
    table[i]=cosf(phase);
    table[i+1024]=sinf(phase);
}

// Reproduce the four 32-element reductions in the split-half RMS/RoPE
// path using one warp. Each octet works on a separate 32-element group.
extern "C" __global__ void image_rotate(const float* input,const float* scale,
        const float* table,float* out,int rows,int heads,int mixed){
    int row=4*blockIdx.x+threadIdx.x/32;
    if(row>=rows)return;
    int lane=threadIdx.x%32;
    input+=128*row; out+=128*row; table+=128*(row/heads);
    // H projection: the mixed kernel visits four stripes per lane.
    // The precise projection retains its original quarter reductions.
    float sum=0.f;
    if(mixed){
        #pragma unroll
        for(int i=lane;i<128;i+=32)sum=fmaf(input[i],input[i],sum);
        sum=warp_sum(sum);
    }else{
        int j=(lane/8)*32+lane%8;
        sum=fmaf(input[j],input[j],input[j+16]*input[j+16])+
                  fmaf(input[j+8],input[j+8],input[j+24]*input[j+24]);
        #pragma unroll
        for(int d=4;d;d/=2)sum+=__shfl_xor_sync(0xffffffff,sum,d);
        sum+=__shfl_xor_sync(0xffffffff,sum,16);
        sum+=__shfl_xor_sync(0xffffffff,sum,8);
    }
    float inv=rsqrtf(sum*(1.f/128.f)+1.e-6f);
    #pragma unroll
    for(int i=lane;i<64;i+=32){
        float a=(input[i]*inv)*scale[i], b=(input[i+64]*inv)*scale[i+64];
        if(mixed){a=half_round(a);b=half_round(b);}
        float c=table[i],s=table[i+64];
        out[i]=fmaf(a,c,-b*s);
        out[i+64]=fmaf(a,s,b*c);
    }
}
