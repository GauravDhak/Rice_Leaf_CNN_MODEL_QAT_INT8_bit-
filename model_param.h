#pragma once
#include "quant_utils_int8.h"

// =====================================================================
// Declarations only. Definitions live in model_param.cpp (weights/biases)
// and quant_params_int8_generated.cpp (QuantParam structs + LOGIT_SCALE),
// both generated from the trained Python QAT model.
//
// WEIGHT LAYOUT = the Keras/TF tensor layout, exported with NO transpose:
//   Conv2D 3x3        (kh, kw, Cin, Cout)
//   DepthwiseConv2D   (kh, kw, C, 1)    -> squeezed to (kh, kw, C)
//   Conv2D 1x1        (1, 1, Cin, Cout) -> squeezed to (Cin, Cout)
//   Dense             (in, out)
// Every kernel below indexes exactly these layouts -- no transpose anywhere.
// =====================================================================

// stem Conv2D 3x3, 3 -> 32, ReLU
extern const weight_t conv2d_weights[3][3][3][32];
extern const acc_t    conv2d_bias[32];
extern const QuantParam qp_conv;

// block 1: DW(32) -> PW(32->64) -> MaxPool
extern const weight_t depthwise_block1_conv[3][3][32];
extern const acc_t    depthwise_block1_bias[32];
extern const QuantParam qp_dw1;
extern const weight_t pointwise_block1_conv[32][64];
extern const acc_t    pointwise_block1_bias[64];
extern const QuantParam qp_pw1;
extern const QuantParam qp_mp1;      // max_pooling2d -> max_pooling2d_fq re-quantization

// block 2: DW(64) -> PW(64->128) -> MaxPool
extern const weight_t depthwise_block2_conv[3][3][64];
extern const acc_t    depthwise_block2_bias[64];
extern const QuantParam qp_dw2;
extern const weight_t pointwise_block2_conv[64][128];
extern const acc_t    pointwise_block2_bias[128];
extern const QuantParam qp_pw2;
extern const QuantParam qp_mp2;

// block 3: DW(128) -> PW(128->256)
extern const weight_t depthwise_block3_conv[3][3][128];
extern const acc_t    depthwise_block3_bias[128];
extern const QuantParam qp_dw3;
extern const weight_t pointwise_block3_conv[128][256];
extern const acc_t    pointwise_block3_bias[256];
extern const QuantParam qp_pw3;

// GAP: 32x32x256 -> 256. M0 already has 1/1024 folded in
// (effective_scale = in_scale / (1024 * out_scale)) -- global_avg_pool()
// applies M0 directly to the raw zero-corrected sum, no separate >>10.
extern const QuantParam qp_gp;

// head
extern const weight_t dense_1_weights[256][128];   // dense_qat (ReLU)
extern const acc_t    dense_1_bias[128];
extern const QuantParam qp_fc1;

extern const weight_t dense_2_weights[128][8];     // dense_1_qat (logits)
extern const acc_t    dense_2_bias[8];
extern const float    LOGIT_SCALE;   // = dense_qat_fq.scale * dense_1_qat.weight_scale
                                      // dense_1_qat's OUTPUT is never fake-quantized in
                                      // the Python model -- no QuantParam for it, no
                                      // requantize call, no out_zp. logit = acc * LOGIT_SCALE.
