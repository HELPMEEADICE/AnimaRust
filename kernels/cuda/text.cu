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
