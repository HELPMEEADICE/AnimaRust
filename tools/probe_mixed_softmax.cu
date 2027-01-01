// This development-only kernel works on the 1024x16x128 block-zero capture.
// The capture paths are unchanged for P*V, Q*K, peak and exp2f. Only the
// denominator and the division are recomputed for each variant.
extern "C" __global__ void capture(
    const float*q, const float*k, const float*v, float*out,
    float*probs,float*scales,float*numer) {
    capture_attention<128,64>(q,k,v,out,1024,1024,16,probs,scales,numer);
}

__device__ __forceinline__ float fold4(float x,int reverse) {
    x=__fadd_rn(x,__shfl_xor_sync(0xffffffff,x,reverse?2:1));
    return __fadd_rn(x,__shfl_xor_sync(0xffffffff,x,reverse?1:2));
}
__device__ __forceinline__ int column(int layout, int y,int j,int u,int g) {
    // g is the number of 8-column fragments in one reduction.
    switch(layout){
        case 0: return 8*j+2*y+u;                  // adjacent mma pair
        case 1: return 8*j+y+4*u;                  // interleaved pair
        case 2: return 2*(g*y+j)+u;                // contiguous lane
        case 3: return (u*g+j)*4+y;                // two half-vectors
        case 4: return 8*(g-1-j)+2*y+u;            // reverse fragment traversal
        case 5: return 8*j+2*y+(1-u);              // reversed pair
        case 6: return 8*((j%2)*(g/2)+j/2)+2*y+u; // two interleaved MMA groups
        default:return 8*(j/2+g/2*(j%2))+y+4*u;
    }
}
__device__ __forceinline__ float join4(float x,float y,float z,float w,int method) {
    if(method==4)return __fadd_rn(__fadd_rn(x,z),__fadd_rn(y,w));
    if(method==5)return __fadd_rn(__fadd_rn(__fadd_rn(x,y),z),w);
    return __fadd_rn(__fadd_rn(x,y),__fadd_rn(z,w));
}
__device__ __forceinline__ float denominator(
    const float* probs, const float* scales, const int *cfg, int y) {
    // Numeric selectors match LAYOUT, METHOD and CARRY in the probe.
    // Reverse swaps XOR-1/2 order only, never the input sequence.
    int g=cfg[0],layout=cfg[1],method=cfg[2],reverse=cfg[3],carry=cfg[4];
    float sum=0.f, second=0.f, third=0.f, fourth=0.f;
    #pragma unroll 1
    for(int tile=0;tile<16;tile++){
        float scale=scales[tile], prev=sum;
        sum=__fmul_rn(sum,scale);
        if(carry==5) {
            second=__fmul_rn(second,scale);
            third=__fmul_rn(third,scale);
            fourth=__fmul_rn(fourth,scale);
        }
        float local=0.f;
        #pragma unroll 1
        for(int start=0;start<64;start+=g*8) {
            float a=(carry==3||carry==5)?sum:0.f;
            float b=carry==5?second:0.f;
            float c=carry==5?third:0.f;
            float d=carry==5?fourth:0.f;
            #pragma unroll 1
            for(int j=0;j<g;j++){
                int p=tile*64+start;
                float x=probs[p+column(layout,y,j,0,g)];
                float z=probs[p+column(layout,y,j,1,g)];
                if(method==0) {
                    a=__fadd_rn(__fadd_rn(a,x),z);
                } else if(method==1) {
                    a=__fadd_rn(a,__fadd_rn(x,z));
                } else if(method==2) {
                    a=__fadd_rn(a,x); b=__fadd_rn(b,z);
                } else if(method<=5) {
                    if(j%2==0){a=__fadd_rn(a,x); b=__fadd_rn(b,z);}
                    else {c=__fadd_rn(c,x); d=__fadd_rn(d,z);}
                } else if(method==6) {
                    if(j<g/2)a=__fadd_rn(__fadd_rn(a,x),z);
                    else b=__fadd_rn(__fadd_rn(b,x),z);
                } else if(method==7) {
                    if(j%2==0)a=__fadd_rn(a,__fadd_rn(x,z));
                    else b=__fadd_rn(b,__fadd_rn(x,z));
                } else {
                    float pair=__fadd_rn(x,z);
                    if((j&3)==0)a=__fadd_rn(a,pair);
                    if((j&3)==1)b=__fadd_rn(b,pair);
                    if((j&3)==2)c=__fadd_rn(c,pair);
                    if((j&3)==3)d=__fadd_rn(d,pair);
                }
            }
            if(carry==5) {
                sum=a; second=b; third=c; fourth=d;
                continue;
            }
            float part=join4(a,b,c,d,method);
            if(carry==0)sum=__fadd_rn(sum,fold4(part,reverse));
            if(carry==1)local=__fadd_rn(local,fold4(part,reverse));
            if(carry==2)sum=__fadd_rn(sum,part);
            if(carry==3)sum=part;
            if(carry==4)sum=__fmaf_rn(prev,scale,fold4(part,reverse));
            if(carry==6)local=__fadd_rn(local,part);
            if(carry==7)sum=__fmaf_rn(prev,scale,part);
        }
        if(carry==1)sum=__fadd_rn(sum,local);
        if(carry==6)sum=__fadd_rn(sum,fold4(local,reverse));
    }
    if(carry==5)sum=join4(sum,second,third,fourth,method);
    if(carry==2||carry==3||carry==5||carry==7)sum=fold4(sum,reverse);
    return sum;
}

extern "C" __global__ void evaluate(
    const float*probs,const float*scales,const float*numer,const float*expected,
    const int*configs,int*stats,float*replay,int offset) {
    int idx=blockIdx.y+offset;
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/4, y=threadIdx.x%4;
    float sum=denominator(probs+row*1024,scales+row*16,configs+5*idx,y);
    float inv=__frcp_rn(sum), approx;
    asm("rcp.approx.f32 %0,%1;":"=f"(approx):"f"(sum));
    int different[4]={}, maxima[4]={};
    #pragma unroll 1
    for(int i=row*128+y;i<(row+1)*128;i+=4) {
        float x=numer[i], ref=expected[i];
        float values[4]={__fmul_rn(x,inv),__fdiv_rn(x,sum),__fmul_rn(x,approx),__fdividef(x,sum)};
        // Preserve the original 32-column result and today's 64-column
        // result for an independent bitwise replay check in Python.
        if(idx==0)replay[i]=half_round(values[0]);
        if(idx==5)replay[1024*16*128+i]=half_round(values[2]);
        #pragma unroll
        for(int j=0;j<4;j++){
            float actual=half_round(values[j]);
            if(__float_as_int(actual)!=__float_as_int(ref)){
                different[j]++;
                maxima[j]=max(maxima[j],__float_as_int(fabsf(actual-ref)));
            }
        }
    }
    #pragma unroll
    for(int j=0;j<4;j++){
        int* ptr=stats+(idx*4+j)*4;
        if(threadIdx.x==0)atomicAdd(ptr+3,1);
        unsigned rows=__ballot_sync(0xffffffff,different[j]!=0);
        if(different[j]){
            atomicAdd(ptr,different[j]);
            atomicMax(ptr+1,maxima[j]);
        }
        if(y==0 && ((rows>>(threadIdx.x%32))&15))atomicAdd(ptr+2,1);
    }
}
