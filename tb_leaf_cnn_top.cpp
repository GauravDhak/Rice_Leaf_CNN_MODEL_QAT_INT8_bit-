// C-simulation testbench for leaf_cnn_top.
//   input : text file, 49152 ints in [-128,127], order H,W,C (RGB)  (image_to_hls_int8.py)
//   output: 8 float32 softmax probabilities on the AXI4-Stream (one per 32-bit beat)
#include "leaf_cnn_top.h"
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>

static const char *CLASS_NAMES[8] = {"bacterial_blight", "brown_spot", "healthy_leaf", "hipsa",
                                     "leaf_blast", "leaf_scald", "narrow_brown_spot", "sheath_blight"};
int main(int argc, char **argv) {
    if (argc < 2) { std::cerr << "usage: " << argv[0] << " input_image_int8.txt\n"; return 1; }
    std::ifstream fin(argv[1]);
    if (!fin) { std::cerr << "cannot open " << argv[1] << "\n"; return 1; }
    const int N = 128 * 128 * 3;
    hls::stream<AXI_VAL> in_s("in"), out_s("out");
    for (int i = 0; i < N; i++) {
        int v;
        if (!(fin >> v)) { std::cerr << "input has only " << i << " values\n"; return 1; }
        if (v < -128 || v > 127) { std::cerr << "value " << v << " outside int8\n"; return 1; }
        AXI_VAL b; b.data = 0;
        b.data.range(7, 0) = (ap_uint<8>)(unsigned)(v & 0xFF);
        b.keep = 0xF; b.strb = 0xF; b.user = 0; b.id = 0; b.dest = 0; b.last = (i == N - 1);
        in_s.write(b);
    }
    leaf_cnn_top(in_s, out_s);
    float p[8];
    for (int i = 0; i < 8; i++) {
        if (out_s.empty()) { std::cerr << "output stream ran dry at " << i << "\n"; return 1; }
        unsigned int u = out_s.read().data.to_uint();
        std::memcpy(&p[i], &u, 4);          // reinterpret the 32-bit beat as IEEE-754 float
    }
    int best = 0;
    for (int i = 0; i < 8; i++) { std::cout << "prob[" << i << "] = " << p[i] << "\n"; if (p[i] > p[best]) best = i; }
    std::cout << "Predicted class: " << best << " (" << CLASS_NAMES[best] << ")\n";
    return 0;
}
