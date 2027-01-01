// Odd polynomial near zero, a polynomial approximation of log2(erfc)
// on the tails. Round each stage once to match the FP32 GELU path.
float accurate_erf(float x) {
    float u=abs(x);
    if(u>=4.0) return sign(x);
    bool tail=u>=1.00296;
    float t=tail?u:x*x;
    float p=tail?0.000112198715:8.4834945e-5;
    p=fma(p,t,tail?-0.0013275252:-0.00082130916);
    p=fma(p,t,tail?0.008396535:0.005213489);
    p=fma(p,t,tail?-0.040246584:-0.026868774);
    p=fma(p,t,tail?0.15950431:0.11284005);
    p=fma(p,t,tail?0.9129177:-0.37612665);
    p=fma(p,t,tail?0.62906003:0.12837915);
    return tail?sign(x)*(1.0-exp2(fma(p,-u,-u))):fma(p,x,x);
}
