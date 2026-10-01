#pragma once
#include "leaf_cnn_top.h"
#include <hls_math.h>

// =====================================================================
// Depthwise 3x3, stride 1, 'same' padding, fused ReLU, then *_fq.
// Weights D[kh][kw][c]   (Keras (kh,kw,C,1) squeezed; no transpose).
// =====================================================================
template<int MAX_W, int MAX_C>
void depth_wise(hls::stream<data_t> &in, hls::stream<data_t> &out,
                int H, int W, int C,
                const weight_t D[3][3][MAX_C], const acc_t B[MAX_C],
                const QuantParam &qp)
{
#pragma HLS INLINE OFF
    const int PAR = 8;

    static data_t lb0[MAX_W + 2][MAX_C];
    static data_t lb1[MAX_W + 2][MAX_C];
    static data_t lb2[MAX_W + 2][MAX_C];
#pragma HLS ARRAY_PARTITION variable=lb0 dim=2 cyclic factor=PAR
#pragma HLS ARRAY_PARTITION variable=lb1 dim=2 cyclic factor=PAR
#pragma HLS ARRAY_PARTITION variable=lb2 dim=2 cyclic factor=PAR
#pragma HLS ARRAY_PARTITION variable=D   dim=3 cyclic factor=PAR
#pragma HLS ARRAY_PARTITION variable=D   dim=1 complete
#pragma HLS ARRAY_PARTITION variable=D   dim=2 complete

init_rows:
    for (int w = 0; w < W + 2; w++)
        for (int c = 0; c < C; c++) {
#pragma HLS PIPELINE II=1
            lb0[w][c] = qp.in_zp; lb1[w][c] = qp.in_zp; lb2[w][c] = qp.in_zp;
        }

row_loop:
    for (int h = 0; h < H + 2; h++) {
    col_loop:
        for (int w = 0; w < W + 2; w++) {
            const bool pix_valid = (h >= 1 && h <= H) && (w >= 1 && w <= W);

        shift_in:
            for (int c = 0; c < C; c++) {
#pragma HLS PIPELINE II=1
                const data_t p = pix_valid ? in.read() : qp.in_zp;
                lb2[w][c] = lb1[w][c];
                lb1[w][c] = lb0[w][c];
                lb0[w][c] = p;
            }

            if (h >= 2 && w >= 2) {
            groups:
                for (int co = 0; co < C; co += PAR) {
                    acc_t acc_buf[PAR];
#pragma HLS ARRAY_PARTITION variable=acc_buf complete
                compute:
                    for (int p = 0; p < PAR; p++) {
#pragma HLS UNROLL
                        const int c = co + p;
                        acc_t acc = B[c];
                        // rows: lb2 = oldest (kh=0), lb1 (kh=1), lb0 = newest (kh=2)
                        // cols: w-2 (kw=0), w-1 (kw=1), w (kw=2)
                        acc += (acc_t)(((diff_t)lb2[w-2][c] - (diff_t)qp.in_zp) * D[0][0][c]);
                        acc += (acc_t)(((diff_t)lb2[w-1][c] - (diff_t)qp.in_zp) * D[0][1][c]);
                        acc += (acc_t)(((diff_t)lb2[w  ][c] - (diff_t)qp.in_zp) * D[0][2][c]);
                        acc += (acc_t)(((diff_t)lb1[w-2][c] - (diff_t)qp.in_zp) * D[1][0][c]);
                        acc += (acc_t)(((diff_t)lb1[w-1][c] - (diff_t)qp.in_zp) * D[1][1][c]);
                        acc += (acc_t)(((diff_t)lb1[w  ][c] - (diff_t)qp.in_zp) * D[1][2][c]);
                        acc += (acc_t)(((diff_t)lb0[w-2][c] - (diff_t)qp.in_zp) * D[2][0][c]);
                        acc += (acc_t)(((diff_t)lb0[w-1][c] - (diff_t)qp.in_zp) * D[2][1][c]);
                        acc += (acc_t)(((diff_t)lb0[w  ][c] - (diff_t)qp.in_zp) * D[2][2][c]);
                        acc_buf[p] = acc;
                    }
                emit:
                    for (int p = 0; p < PAR; p++) {
#pragma HLS PIPELINE II=1
                        out.write(requantize_relu(acc_buf[p], qp.M0, qp.out_zp));
                    }
                }
            }
        }
    }
}

// =====================================================================
// Pointwise 1x1 conv, fused ReLU, then *_fq.   Weights P[cin][cout] (Keras layout).
// PAR_OC output channels are computed per cycle (Cout must be a multiple).
// =====================================================================
template<int MAX_CIN, int MAX_COUT, int PAR_OC>
void point_wise(hls::stream<data_t> &in, hls::stream<data_t> &out,
                int H, int W, int Cin, int Cout,
                const weight_t P[MAX_CIN][MAX_COUT], const acc_t B[MAX_COUT],
                const QuantParam &qp)
{
#pragma HLS INLINE OFF
    static data_t vec[MAX_CIN];
#pragma HLS ARRAY_PARTITION variable=P cyclic factor=PAR_OC dim=2
#pragma HLS ARRAY_PARTITION variable=B cyclic factor=PAR_OC dim=1

row_loop:
    for (int h = 0; h < H; h++) {
    col_loop:
        for (int w = 0; w < W; w++) {
        rd:
            for (int ic = 0; ic < Cin; ic++) {
#pragma HLS PIPELINE II=1
                vec[ic] = in.read();
            }
        oc_groups:
            for (int oc = 0; oc < Cout; oc += PAR_OC) {
                acc_t acc[PAR_OC];
#pragma HLS ARRAY_PARTITION variable=acc complete
                for (int p = 0; p < PAR_OC; p++) {
#pragma HLS UNROLL
                    acc[p] = B[oc + p];
                }
            mac:
                for (int ic = 0; ic < Cin; ic++) {
#pragma HLS PIPELINE II=1
                    const diff_t d = (diff_t)vec[ic] - (diff_t)qp.in_zp;
                    for (int p = 0; p < PAR_OC; p++) {
#pragma HLS UNROLL
                        acc[p] += (acc_t)(d * P[ic][oc + p]);
                    }
                }
            emit:
                for (int p = 0; p < PAR_OC; p++) {
#pragma HLS PIPELINE II=1
                    out.write(requantize_relu(acc[p], qp.M0, qp.out_zp));
                }
            }
        }
    }
}

// =====================================================================
// MaxPool2D 2x2/2, followed by max_pooling2d_fq re-quantization.
// max() commutes with the (monotonic) affine code, so: take the max in the
// input code domain, then re-quantize to the pooled layer's own (M0, zp).
// =====================================================================
template<int MAX_W, int MAX_C>
void maxpool(hls::stream<data_t> &in, hls::stream<data_t> &out,
             int H, int W, int C, const QuantParam &qp)
{
#pragma HLS INLINE OFF
    static data_t r0[MAX_W][MAX_C];
    static data_t r1[MAX_W][MAX_C];

row_loop:
    for (int h = 0; h < H; h++) {
    col_loop:
        for (int w = 0; w < W; w++) {
        rd:
            for (int c = 0; c < C; c++) {
#pragma HLS PIPELINE II=1
                const data_t pix = in.read();
                r1[w][c] = r0[w][c];
                r0[w][c] = pix;
            }
            if ((h & 1) && (w & 1)) {
            wr:
                for (int c = 0; c < C; c++) {
#pragma HLS PIPELINE II=1
                    data_t m = r1[w - 1][c];
                    if (r1[w][c]     > m) m = r1[w][c];
                    if (r0[w - 1][c] > m) m = r0[w - 1][c];
                    if (r0[w][c]     > m) m = r0[w][c];
                    out.write(requantize_linear((acc_t)((diff_t)m - (diff_t)qp.in_zp), qp.M0, qp.out_zp));
                }
            }
        }
    }
}

// =====================================================================
// Softmax over the 8 logits. Input is already float (acc*LOGIT_SCALE from
// Dense_2) -- no quantization anywhere on this path.
// =====================================================================
template<int N>
void softmax(hls::stream<float> &in, hls::stream<float> &out)
{
#pragma HLS INLINE OFF
    float logits[N], ev[N];
#pragma HLS ARRAY_PARTITION variable=logits complete
#pragma HLS ARRAY_PARTITION variable=ev complete
rd:
    for (int i = 0; i < N; i++) {
#pragma HLS PIPELINE II=1
        logits[i] = in.read();
    }
    float mx = logits[0];
    for (int i = 1; i < N; i++) {
#pragma HLS UNROLL
        if (logits[i] > mx) mx = logits[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < N; i++) {
#pragma HLS PIPELINE II=1
        ev[i] = hls::expf(logits[i] - mx);
        sum += ev[i];
    }
    const float inv = 1.0f / sum;
wr:
    for (int i = 0; i < N; i++) {
#pragma HLS PIPELINE II=1
        out.write(ev[i] * inv);
    }
}
