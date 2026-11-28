// Independent dequant reference for layer-test.
//
// Links against a llama.cpp b12810 build (ggml-base.a) and calls the project's own
// dequantize_row_iq1_s / q2_0 / q8_0 / q6_K / iq4_xs on the exact GGUF rows dumped
// by `layer-test --dump <dir>`. This checks the engine's block layouts against the
// reference implementation, not against another copy of the same Rust code.
//
// Build (msys64 ucrt64, from the rust-engine directory):
//   g++ -O2 -fopenmp tools/dequant-ref.c -o tools/dequant-ref.exe \
//     -I../build/llama-b12810/ggml/include -I../build/llama-b12810/ggml/src \
//     -I../build/llama-b12810/include \
//     ../build/llama-b12810/build-vulkan/ggml/src/ggml-base.a -lm
//
// Run:
//   tools/dequant-ref.exe ../results/raw/layer-test/dump
//
// Inputs in the dump dir: xn_cpu.bin, act0.bin, and the raw rows
// iq1s_e0r0.bin, q2_0_e0r0.bin, q8_0_r0.bin, q6k_r0.bin, iq4xs_tok1000.bin.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "ggml-quants.h"

static void * rd(const char * path, size_t n) {
    FILE * f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    void * p = malloc(n);
    if (fread(p, 1, n, f) != n) { fprintf(stderr, "short read %s\n", path); exit(1); }
    fclose(f);
    return p;
}

static float * rdf(const char * path, size_t n) {
    return (float *) rd(path, n * sizeof(float));
}

static void dot(const char * name, const float * y, const float * x, int n) {
    double d = 0.0, s = 0.0;
    for (int i = 0; i < n; ++i) { d += (double) y[i] * (double) x[i]; s += (double) y[i]; }
    printf("%s dot=%.9e sum=%.9e\n", name, d, s);
}

int main(int argc, char ** argv) {
    if (argc != 2) { fprintf(stderr, "usage: dequant-ref <dumpdir>\n"); return 1; }
    const char * dir = argv[1];
    char p[1024];
    #define PATH(f) (snprintf(p, sizeof p, "%s/%s", dir, f), p)

    float * xn   = rdf(PATH("xn_cpu.bin"), 2304);
    float * act0 = rdf(PATH("act0.bin"), 1152);
    float * y    = (float *) malloc(2304 * sizeof(float));

    dequantize_row_iq1_s((const block_iq1_s *) rd(PATH("iq1s_e0r0.bin"), 450), y, 2304);
    dot("iq1_s e0r0", y, xn, 2304);

    dequantize_row_q8_0((const block_q8_0 *) rd(PATH("q8_0_r0.bin"), 2448), y, 2304);
    dot("q8_0 r0", y, xn, 2304);

    dequantize_row_q6_K((const block_q6_K *) rd(PATH("q6k_r0.bin"), 1890), y, 2304);
    dot("q6_k r0", y, xn, 2304);

    dequantize_row_iq4_xs((const block_iq4_xs *) rd(PATH("iq4xs_tok1000.bin"), 1224), y, 2304);
    double s = 0.0, q = 0.0;
    for (int i = 0; i < 2304; ++i) { s += (double) y[i]; q += (double) y[i] * (double) y[i]; }
    printf("iq4_xs token row sum=%.9e rms=%.9e\n", s, sqrt(q / 2304.0));

    dequantize_row_q2_0((const block_q2_0 *) rd(PATH("q2_0_e0r0.bin"), 324), y, 1152);
    dot("q2_0 e0r0", y, act0, 1152);
    return 0;
}
