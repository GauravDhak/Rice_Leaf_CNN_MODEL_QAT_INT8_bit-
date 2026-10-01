#include "leaf_cnn_top.h"
#include "kernels_template.h"

// Element counts on each stream (per image):
//  s0 input 49152 | s1 conv 524288 | s2 dw1 524288 | s3 pw1 1048576 | s4 mp1 262144
//  s5 dw2 262144  | s6 pw2 524288  | s7 mp2 131072  | s8 dw3 131072  | s9 pw3 262144
//  s10 GAP 256    | s11 fc1 128    | s12 logits (float32) 8 | s13 probabilities (float32) 8
// FIFO depths do not affect C-simulation; verify them in RTL co-simulation.

void leaf_cnn_top(hls::stream<AXI_VAL> &in_stream, hls::stream<AXI_VAL> &out_stream) {
#pragma HLS INTERFACE axis port=in_stream
#pragma HLS INTERFACE axis port=out_stream
#pragma HLS INTERFACE ap_ctrl_none port=return
#pragma HLS DATAFLOW

    hls::stream<data_t> s0("s0"), s1("s1"), s2("s2"), s3("s3"), s4("s4"), s5("s5"),
                        s6("s6"), s7("s7"), s8("s8"), s9("s9"), s10("s10"), s11("s11");
    hls::stream<float>  s12("s12"), s13("s13");

#pragma HLS STREAM variable=s0  depth=512
#pragma HLS STREAM variable=s1  depth=512
#pragma HLS STREAM variable=s2  depth=512
#pragma HLS STREAM variable=s3  depth=1024
#pragma HLS STREAM variable=s4  depth=256
#pragma HLS STREAM variable=s5  depth=256
#pragma HLS STREAM variable=s6  depth=1024
#pragma HLS STREAM variable=s7  depth=128
#pragma HLS STREAM variable=s8  depth=128
#pragma HLS STREAM variable=s9  depth=1024
#pragma HLS STREAM variable=s10 depth=256
#pragma HLS STREAM variable=s11 depth=256
#pragma HLS STREAM variable=s12 depth=16
#pragma HLS STREAM variable=s13 depth=16

    axis_to_stream(in_stream, s0);
    conv2d(s0, s1, conv2d_weights, conv2d_bias, qp_conv);

    depth_wise<128, 32>(s1, s2, 128, 128, 32, depthwise_block1_conv, depthwise_block1_bias, qp_dw1);
    point_wise<32, 64, 16>(s2, s3, 128, 128, 32, 64, pointwise_block1_conv, pointwise_block1_bias, qp_pw1);
    maxpool<128, 64>(s3, s4, 128, 128, 64, qp_mp1);

    depth_wise<64, 64>(s4, s5, 64, 64, 64, depthwise_block2_conv, depthwise_block2_bias, qp_dw2);
    point_wise<64, 128, 16>(s5, s6, 64, 64, 64, 128, pointwise_block2_conv, pointwise_block2_bias, qp_pw2);
    maxpool<64, 128>(s6, s7, 64, 64, 128, qp_mp2);

    depth_wise<32, 128>(s7, s8, 32, 32, 128, depthwise_block3_conv, depthwise_block3_bias, qp_dw3);
    point_wise<128, 256, 16>(s8, s9, 32, 32, 128, 256, pointwise_block3_conv, pointwise_block3_bias, qp_pw3);

    global_avg_pool(s9, s10, qp_gp);
    Dense_1(s10, s11, dense_1_weights, dense_1_bias, qp_fc1);
    Dense_2(s11, s12, dense_2_weights, dense_2_bias, qp_fc1.out_zp, LOGIT_SCALE);
    softmax<8>(s12, s13);
    softmax_to_axis(s13, out_stream);
}
