float accurate_exp(float x) {
    // Reduce the argument before exp2 to keep fractional bits for the
    // softmax tails. log2(e) is split at the nearest FP32 value.
    const float hi=1.4426950408889634, lo=1.9259629911e-8;
    float e=clamp(floor(x*hi),-126.0,126.0);
    float rem=fma(x,lo,fma(x,hi,-e));
    return exp2(rem)*uintBitsToFloat(uint(int(e)+127)<<23);
}

// Both positive softmax totals and the SiLU denominator are >= 1.
// One residual correction compensates for approximate reciprocal rounding.
float accurate_div(float x,float y) {
    if(isinf(y)) return 0.0;
    float inv=1.0/y;
    precise float ratio=x*inv;
    return fma(fma(-ratio,y,x),inv,ratio);
}
