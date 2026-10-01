#pragma once
#include <hls_stream.h>
#include <ap_axi_sdata.h>
#include "quant_utils_int8.h"
#include "model_param.h"

typedef ap_axiu<32, 1, 1, 1> AXI_VAL;

// ---- non-template kernels (kernels_nontemplate.cpp) ----
void axis_to_stream(hls::stream<AXI_VAL> &in, hls::stream<data_t> &out);

void conv2d(hls::stream<data_t> &in, hls::stream<data_t> &out,
            const weight_t W[3][3][3][32], const acc_t B[32], const QuantParam &qp);

void global_avg_pool(hls::stream<data_t> &in, hls::stream<data_t> &out, const QuantParam &qp);

void Dense_1(hls::stream<data_t> &in, hls::stream<data_t> &out,
             const weight_t W[256][128], const acc_t B[128], const QuantParam &qp);

// logits: emits the FLOAT logit directly (acc * logit_scale). No QuantParam --
// dense_1_qat's output is never fake-quantized in the Python model.
void Dense_2(hls::stream<data_t> &in, hls::stream<float> &out,
             const weight_t W[128][8], const acc_t B[8],
             const data_t in_zp, const float logit_scale);

void softmax_to_axis(hls::stream<float> &in, hls::stream<AXI_VAL> &out);

// ---- template kernels: definitions in kernels_template.h ----
// (depth_wise, point_wise, maxpool, softmax -- declared there, not here,
//  since template definitions must be visible at every instantiation site)

void leaf_cnn_top(hls::stream<AXI_VAL> &in_stream, hls::stream<AXI_VAL> &out_stream);
