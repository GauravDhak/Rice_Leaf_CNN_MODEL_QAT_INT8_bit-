#include "leaf_cnn_top.h"

// ---------------------------------------------------------------------
// AXI4-Stream -> int8 stream. Input = quantized image, layout H,W,C (RGB),
// code = pixel - 128 (input_quant: scale 1/255, zero_point -128).
// ---------------------------------------------------------------------
void axis_to_stream(hls::stream<AXI_VAL> &in, hls::stream<data_t> &out) {
#pragma HLS INLINE OFF
    const int TOTAL_INPUT = 128 * 128 * 3;
input_loop:
    for (int i = 0; i < TOTAL_INPUT; i++) {
#pragma HLS PIPELINE II=1
        AXI_VAL tmp = in.read();
        ap_uint<8> raw = tmp.data.range(7, 0);
        out.write((data_t)raw);          // byte -> signed int8 (two's complement)
    }
}

// ---------------------------------------------------------------------
// Conv2D 3x3, stride 1, 'same' padding, 3 -> 32, fused ReLU.
// Padding value = in_zp (real 0.0), matching Keras zero padding.
// Weights: W[kh][kw][cin][cout]  (Keras layout, no transpose).
// ---------------------------------------------------------------------
void conv2d(hls::stream<data_t> &in, hls::stream<data_t> &out,
            const weight_t W[3][3][3][32], const acc_t B[32], const QuantParam &qp) {
#pragma HLS INLINE OFF
    const int IN_H = 128, IN_W = 128, IN_C = 3, OUT_C = 32, PAR = 4;

    static data_t lb[3][IN_W + 2][IN_C];
#pragma HLS ARRAY_PARTITION variable=lb complete dim=1
#pragma HLS ARRAY_PARTITION variable=lb complete dim=3
#pragma HLS ARRAY_PARTITION variable=W cyclic factor=4 dim=4
#pragma HLS ARRAY_PARTITION variable=B cyclic factor=4 dim=1

lb_init:
    for (int r = 0; r < 3; r++)
        for (int x = 0; x < IN_W + 2; x++)
            for (int c = 0; c < IN_C; c++) {
#pragma HLS PIPELINE II=1
                lb[r][x][c] = qp.in_zp;
            }

row_loop:
    for (int y = 0; y < IN_H + 2; y++) {
        const int r0 = y % 3;
        const int r1 = (y + 2) % 3;
        const int r2 = (y + 1) % 3;
        const bool row_valid = (y >= 1 && y <= IN_H);

    col_loop:
        for (int x = 0; x < IN_W + 2; x++) {
            const bool pix_valid = row_valid && (x >= 1 && x <= IN_W);

            data_t pix[IN_C];
#pragma HLS ARRAY_PARTITION variable=pix complete
            for (int c = 0; c < IN_C; c++) {
#pragma HLS UNROLL
                pix[c] = pix_valid ? in.read() : qp.in_zp;
            }
            for (int c = 0; c < IN_C; c++) {
#pragma HLS UNROLL
                lb[r0][x][c] = pix[c];
            }

            if (y >= 2 && x >= 2) {
                // win[kh][kw][c]: kh=0 -> oldest (top) row, kw=0 -> left column
                data_t win[3][3][IN_C];
#pragma HLS ARRAY_PARTITION variable=win complete dim=0
                for (int c = 0; c < IN_C; c++) {
#pragma HLS UNROLL
                    win[0][0][c] = lb[r2][x - 2][c]; win[0][1][c] = lb[r2][x - 1][c]; win[0][2][c] = lb[r2][x][c];
                    win[1][0][c] = lb[r1][x - 2][c]; win[1][1][c] = lb[r1][x - 1][c]; win[1][2][c] = lb[r1][x][c];
                    win[2][0][c] = lb[r0][x - 2][c]; win[2][1][c] = lb[r0][x - 1][c]; win[2][2][c] = lb[r0][x][c];
                }

            oc_groups:
                for (int fo = 0; fo < OUT_C; fo += PAR) {
                    acc_t sum[PAR];
#pragma HLS ARRAY_PARTITION variable=sum complete
                    for (int o = 0; o < PAR; o++) {
#pragma HLS UNROLL
                        sum[o] = B[fo + o];
                    }
                    for (int kh = 0; kh < 3; kh++) {
#pragma HLS UNROLL
                        for (int kw = 0; kw < 3; kw++) {
#pragma HLS UNROLL
                            for (int c = 0; c < IN_C; c++) {
#pragma HLS UNROLL
                                const diff_t d = (diff_t)win[kh][kw][c] - (diff_t)qp.in_zp;
                                for (int o = 0; o < PAR; o++) {
#pragma HLS UNROLL
                                    sum[o] += (acc_t)(d * W[kh][kw][c][fo + o]);
                                }
                            }
                        }
                    }
                write_group:
                    for (int o = 0; o < PAR; o++) {
#pragma HLS PIPELINE II=1
                        out.write(requantize_relu(sum[o], qp.M0, qp.out_zp));
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------
// GlobalAveragePooling2D (32x32x256 -> 256), then gap_fq.
// qp.M0 already has 1/1024 folded in (effective_scale = in_scale /
// (1024*out_scale)); applied directly to the raw zero-corrected sum,
// NOT to an explicitly-averaged value -- do not add a separate >>10 here,
// that would divide by 1024 twice.
// ---------------------------------------------------------------------
void global_avg_pool(hls::stream<data_t> &in, hls::stream<data_t> &out, const QuantParam &qp) {
#pragma HLS INLINE OFF
    const int H = 32, W = 32, C = 256;
    acc_t sum[C];
#pragma HLS ARRAY_PARTITION variable=sum cyclic factor=4

init_sum:
    for (int c = 0; c < C; c++) {
#pragma HLS PIPELINE II=1
        sum[c] = 0;
    }
acc_hw:
    for (int h = 0; h < H; h++) {
        for (int w = 0; w < W; w++) {
            for (int c = 0; c < C; c++) {
#pragma HLS PIPELINE II=1
                const data_t x = in.read();
                sum[c] += (acc_t)((diff_t)x - (diff_t)qp.in_zp);
            }
        }
    }
emit:
    for (int c = 0; c < C; c++) {
#pragma HLS PIPELINE II=1
        out.write(requantize_linear(sum[c], qp.M0, qp.out_zp));
    }
}

// ---------------------------------------------------------------------
// dense_qat: 256 -> 128, fused ReLU, then dense_qat_fq. W[in][out] (Keras layout).
// ---------------------------------------------------------------------
void Dense_1(hls::stream<data_t> &in, hls::stream<data_t> &out,
             const weight_t W[256][128], const acc_t B[128], const QuantParam &qp) {
#pragma HLS INLINE OFF
    const int IN_DIM = 256, OUT_DIM = 128, P = 8;

    data_t xin[IN_DIM];
    acc_t  acc[OUT_DIM];
#pragma HLS ARRAY_PARTITION variable=acc cyclic factor=8
#pragma HLS ARRAY_PARTITION variable=W   cyclic factor=8 dim=2
#pragma HLS ARRAY_PARTITION variable=B   cyclic factor=8

rd:
    for (int i = 0; i < IN_DIM; i++) {
#pragma HLS PIPELINE II=1
        xin[i] = in.read();
    }
bias_init:
    for (int o = 0; o < OUT_DIM; o++) {
#pragma HLS PIPELINE II=1
        acc[o] = B[o];
    }
mac:
    for (int i = 0; i < IN_DIM; i++) {
        const diff_t d = (diff_t)xin[i] - (diff_t)qp.in_zp;
        for (int o0 = 0; o0 < OUT_DIM; o0 += P) {
#pragma HLS PIPELINE II=1
            for (int p = 0; p < P; p++) {
#pragma HLS UNROLL
                acc[o0 + p] += (acc_t)(d * W[i][o0 + p]);
            }
        }
    }
wr:
    for (int o = 0; o < OUT_DIM; o++) {
#pragma HLS PIPELINE II=1
        out.write(requantize_relu(acc[o], qp.M0, qp.out_zp));
    }
}

// ---------------------------------------------------------------------
// dense_1_qat (logits): 128 -> 8, W[in][out]. NOT fake-quantized on output
// in the Python model -- emits the float logit directly, no requantize call.
// ---------------------------------------------------------------------
void Dense_2(hls::stream<data_t> &in, hls::stream<float> &out,
             const weight_t W[128][8], const acc_t B[8],
             const data_t in_zp, const float logit_scale) {
#pragma HLS INLINE OFF
    const int IN_DIM = 128, OUT_DIM = 8;
    acc_t acc[OUT_DIM];
#pragma HLS ARRAY_PARTITION variable=acc complete
#pragma HLS ARRAY_PARTITION variable=W   complete dim=2

    for (int o = 0; o < OUT_DIM; o++) {
#pragma HLS UNROLL
        acc[o] = B[o];
    }
mac:
    for (int i = 0; i < IN_DIM; i++) {
#pragma HLS PIPELINE II=1
        const diff_t d = (diff_t)in.read() - (diff_t)in_zp;
        for (int o = 0; o < OUT_DIM; o++) {
#pragma HLS UNROLL
            acc[o] += (acc_t)(d * W[i][o]);
        }
    }
wr:
    for (int o = 0; o < OUT_DIM; o++) {
#pragma HLS PIPELINE II=1
        out.write((float)acc[o] * logit_scale);
    }
}

// ---------------------------------------------------------------------
// probabilities -> AXI4-Stream, one IEEE-754 float32 per 32-bit beat.
// ---------------------------------------------------------------------
void softmax_to_axis(hls::stream<float> &in, hls::stream<AXI_VAL> &out) {
#pragma HLS INLINE OFF
out_loop:
    for (int i = 0; i < 8; i++) {
#pragma HLS PIPELINE II=1
        union { float f; unsigned int u; } cv;
        cv.f = in.read();
        AXI_VAL beat;
        beat.data = cv.u;
        beat.keep = 0xF;
        beat.strb = 0xF;
        beat.user = 0;
        beat.id   = 0;
        beat.dest = 0;
        beat.last = (i == 7);
        out.write(beat);
    }
}
