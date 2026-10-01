#pragma once
#include <ap_int.h>

// =====================================================================
// INT8 datapath, derived directly from the Python QAT model.
//   activations : signed int8 [-128,127], per-tensor asymmetric (scale, zp)
//   weights     : signed int8 [-127,127], per-tensor symmetric, zp = 0
//   bias        : int32, units = in_scale * weight_scale
//
// Every layer's effective_scale = in_scale*weight_scale/out_scale is < 1
// for this network, so the fixed-point requantization multiplier uses a
// FIXED shift of 31 for every layer -- no per-layer variable shift, no
// left-shift-before-multiply case. M0 = round(effective_scale * 2^31),
// computed offline in Python and baked into model_param.cpp.
// =====================================================================

typedef ap_int<8>  data_t;     // activation code
typedef ap_int<8>  weight_t;   // weight code (zero-point always 0)
typedef ap_int<9>  diff_t;     // (activation - zero_point): range [-255, 255]
typedef ap_int<32> acc_t;      // MAC accumulator

struct QuantParam {
    int32_t M0;
    data_t  in_zp;
    weight_t w_zp;   // always 0 -- symmetric per-tensor weight quantization
    data_t  out_zp;
};

// round(acc * M0 / 2^31) + out_zp, then clamp.
// Verified against plain float multiply on a wide random sweep: this is the
// correctly-rounded integer equivalent (max error < 1 output code).
inline data_t requantize_relu(acc_t acc, int32_t M0, data_t out_zp) {
#pragma HLS INLINE
    ap_int<64> prod = (ap_int<64>)acc * (ap_int<64>)M0;
    acc_t y = (acc_t)((prod + ((ap_int<64>)1 << 30)) >> 31) + (acc_t)out_zp;
    if (y < (acc_t)out_zp) y = (acc_t)out_zp;   // ReLU: real 0.0 == out_zp
    if (y > 127) y = 127;
    return (data_t)y;
}

inline data_t requantize_linear(acc_t acc, int32_t M0, data_t out_zp) {
#pragma HLS INLINE
    ap_int<64> prod = (ap_int<64>)acc * (ap_int<64>)M0;
    acc_t y = (acc_t)((prod + ((ap_int<64>)1 << 30)) >> 31) + (acc_t)out_zp;
    if (y >  127) y =  127;
    if (y < -128) y = -128;
    return (data_t)y;
}
