float accurate_exp(float x) {
    // Reduce the argument before exp2 to keep fractional bits for the
    // softmax tails. log2(e) is split at the nearest FP32 value.
    const float hi=1.4426950408889634, lo=1.9259629911e-8;
    // Map the supported exponent range to [0,1] first. A fused residual
    // corrects the case where multiplication rounded up to an integer.
    float t=clamp(fma(x,0.00572498,0.5),0.0,1.0);
    float n=floor(t*252.0);
    float e=n-126.0-(fma(t,252.0,-n)<0.0 ? 1.0 : 0.0);
    float rem=fma(x,lo,fma(x,hi,-e));
    return exp2(rem)*uintBitsToFloat(uint(int(e)+127)<<23);
}

// One residual correction compensates for approximate reciprocal rounding.
float accurate_div(float x,float y) {
    if(isinf(y)) return 0.0;
    float inv=1.0/y;
    precise float ratio=x*inv;
    return fma(fma(-ratio,y,x),inv,ratio);
}
