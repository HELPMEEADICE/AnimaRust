// Binary16 round-to-nearest-even, widened to FP32. Adjacent pack/unpack
// conversions can be folded away by the driver when storage stays FP32.
float half_round(float x) {
    uint bits = floatBitsToUint(x);
    uint magnitude = bits & 0x7fffffffu;
    uint signbit = bits & 0x80000000u;
    // Normal results retain ten fraction bits. At an exact halfway case
    // only an odd retained low bit rounds up. Carries adjust the exponent.
    uint result = (magnitude + 0xfffu + ((magnitude >> 13) & 1u)) & 0xffffe000u;
    if (magnitude < 0x38800000u) {
        // Subnormal results use units of 2^-24, including ties at zero
        // and the transition to 2^-14. Both scale factors are exact.
        precise float units = roundEven(abs(x) * 16777216.0);
        result = floatBitsToUint(units * 5.9604644775390625e-8);
    } else if (magnitude >= 0x477ff000u) {
        result = magnitude > 0x7f800000u ? 0x7fc00000u : 0x7f800000u;
    }
    return uintBitsToFloat(signbit | result);
}
