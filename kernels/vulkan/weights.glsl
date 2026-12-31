// Little-endian row-major half, signed byte, FP8, or GGML blocks.
// See ggml/src/ggml-common.h and ggml/src/ggml-quants.c in llama.cpp.
// Byte and half addressing handle even block sizes not divisible by four.
layout(binding=2,std430) readonly buffer W { uint weights[]; };
layout(binding=3,std430) readonly buffer S { float scales[]; };
layout(push_constant) uniform Params { uint m, n, k, format_id; };

uint u8(uint p) { return bitfieldExtract(weights[p/4],int(p%4)*8,8); }
int i8(uint p) { return bitfieldExtract(int(weights[p/4]),int(p%4)*8,8); }
float half_at(uint p) { return unpackHalf2x16(weights[p/4])[(p/2)%2]; }

float e4m3fn(uint code) {
    uint sign_bit=(code&128u)<<24;
    uint mag=code&127u;
    if(mag==127u) return uintBitsToFloat(sign_bit|0x7fc00000u);
    if(mag<8u) return uintBitsToFloat(sign_bit|floatBitsToUint(float(mag)/512.0));
    // Bias 7 -> 127, and move the three fractional bits to the FP32 mantissa.
    return uintBitsToFloat(sign_bit|((mag+(120u<<3))<<20));
}

float get_weight(uint row, uint col) {
    uint i=row*k+col;
    if(format_id==0) return unpackHalf2x16(weights[i/2])[i%2];
    if(format_id==1) return i8(i)*scales[row];
    if(format_id==256) return e4m3fn(u8(i))*scales[row];
    // E5M2 has the same exponent bias and bit layout as the top byte of FP16.
    if(format_id==257) return unpackHalf2x16(u8(i)<<8).x*scales[row];
    if(format_id==8) { // Q8_0
        uint p=i/32*34;
        return half_at(p)*i8(p+2+i%32);
    }
    uint j=i%256;
    if(format_id==14) { // Q6_K
        uint p=i/256*210;
        uint lo=(u8(p+j/128*64+j%64)>>(j/64%2*4))&15;
        uint hi=(u8(p+128+j/128*32+j%32)>>(j/32%4*2))&3;
        return half_at(p+208)*i8(p+192+j/16)*(int(lo|(hi<<4))-32);
    }
    // Q4_K and Q5_K have eight groups with packed six-bit scales and minima.
    uint qoff=format_id==13?48:16;
    uint p=i/256*(qoff+128), g=j/32, l=j%32;
    uint a=u8(p+4+g%4), b=u8(p+8+g%4), c=u8(p+12+g%4);
    uint sc=g<4?(a&63):((c&15)|((a>>6)<<4));
    uint mn=g<4?(b&63):((c>>4)|((b>>6)<<4));
    uint q=(u8(p+qoff+g/2*32+l)>>(g%2*4))&15;
    if(format_id==13) q|=((u8(p+16+l)>>g)&1)<<4;
    return half_at(p)*sc*q-half_at(p+2)*mn;
}
