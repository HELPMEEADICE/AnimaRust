// One group per row. Reduce contiguous sets of four values, as in the
// vectorized Torch normalization kernels. For equal-sized partial statistics,
// Welford's cross term is delta^2 * samples_per_group / 2.
__device__ __forceinline__ float2 combine_norm(float2 a, float2 b, float count) {
    float d = a.x - b.x;
    return make_float2((a.x + b.x)*0.5f, (a.y + b.y) + d*d*(count*0.5f));
}
extern "C" __global__ void vector_norm(const float *x,const float *w,float *out,
    int rows,int width,float eps,int ada) {
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    bool narrow=width<=128;
    int row=narrow ? blockIdx.x*4+warp : blockIdx.x;
    if(row>=rows)return;
    x+=row*width; out+=row*width;
    float2 r=make_float2(0.f,0.f);
    int total=0;
    int first=narrow ? lane : threadIdx.x;
    for(int j=first; j<width/4; j+=128){
        float4 a=((const float4*)x)[j];
        float v[4]={a.x,a.y,a.z,a.w};
        #pragma unroll
        for(int i=0;i<4;i++){
            ++total;
            if(ada){
                float delta=v[i]-r.x;
                r.x=fmaf(delta,1.f/total,r.x);
                r.y=fmaf(delta,v[i]-r.x,r.y);
            } else r.y=fmaf(v[i],v[i],r.y);
        }
    }
    float count=total;
    #pragma unroll
    for(int d=16;d;d/=2){
        float2 b=make_float2(__shfl_down_sync(0xffffffff,r.x,d),__shfl_down_sync(0xffffffff,r.y,d));
        r=combine_norm(r,b,count);
        count*=2.f;
    }
    if(narrow){
        // Only RMSNorm takes this branch, so inactive lanes contribute zero.
        r.y=__shfl_sync(0xffffffff,r.y,0);
    } else {
        __shared__ float2 partial[4];
        if(!lane)partial[warp]=r;
        __syncthreads();
        if(threadIdx.x==0){
            float2 a=combine_norm(partial[0],partial[2],count);
            float2 b=combine_norm(partial[1],partial[3],count);
            partial[0]=combine_norm(a,b,2.f*count);
        }
        __syncthreads();
        r=partial[0];
    }
    float inv=rsqrtf(r.y/width+eps);
    for(int i=narrow?lane:threadIdx.x;i<width;i+=narrow?32:128) {
        float v=(x[i]-r.x)*inv;
        if(ada==3)v=half_round(v);
        float scale=ada?1.f+w[i+width]:0.f;
        if(ada>=2)scale=half_round(scale);
        out[i]=ada?__fmul_rn(v,scale)+w[i]:v*w[i];
    }
}
