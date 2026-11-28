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

static int exists(const char * path) {
    FILE * f = fopen(path, "rb");
    if (f) { fclose(f); return 1; }
    return 0;
}

static void q4_cache_check(const char * name, const char * xfile, const char * cachefile) {
    float * x = rdf(xfile, 1024);
    unsigned char * gpu = (unsigned char *) rd(cachefile, 640);
    block_q4_0 * q = (block_q4_0 *) malloc(1024 / 32 * sizeof(block_q4_0));
    quantize_row_q4_0_ref(x, q, 1024);
    int dd = 0, dq = 0;
    for (int b = 0; b < 32; ++b) {
        const unsigned char * d = (const unsigned char *) &q[b].d;
        if (d[0] != gpu[b * 20 + 0] || d[1] != gpu[b * 20 + 1]) {
            dd++;
        }
        for (int j = 0; j < 16; ++j) {
            if (q[b].qs[j] != gpu[b * 20 + 2 + j]) {
                dq++;
            }
        }
    }
    printf("%s block0: x=[%.6f %.6f %.6f %.6f] d=%.9g qs=%02x %02x %02x %02x | gpu d=%02x%02x qs=%02x %02x %02x %02x\n",
        name, x[0], x[1], x[2], x[3], ggml_fp16_to_fp32(q[0].d), q[0].qs[0], q[0].qs[1], q[0].qs[2], q[0].qs[3],
        gpu[0], gpu[1], gpu[2], gpu[3], gpu[4], gpu[5]);
    printf("%s q4_0 cache: %d differing d bytes, %d differing qs bytes (of 640)\n", name, dd, dq);
}

int main(int argc, char ** argv) {
    if (argc != 2) { fprintf(stderr, "usage: dequant-ref <dumpdir>\n"); return 1; }
    const char * dir = argv[1];
    char p[1024];
    #define PATH(f) (snprintf(p, sizeof p, "%s/%s", dir, f), p)

    float * y    = (float *) malloc(2304 * sizeof(float));
    if (exists(PATH("xn_cpu.bin"))) {
    float * xn   = rdf(PATH("xn_cpu.bin"), 2304);
    float * act0 = rdf(PATH("act0.bin"), 1152);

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
    }

    if (exists(PATH("x.bin"))) {
        float * x = rdf(PATH("x.bin"), 2304);
        float * yy = (float *) malloc(2304 * sizeof(float));
        if (exists(PATH("nvfp4_r0.bin"))) {
            dequantize_row_nvfp4((const block_nvfp4 *) rd(PATH("nvfp4_r0.bin"), 648), yy, 1152);
            dot("nvfp4 r0", yy, x, 1152);
        }
        if (exists(PATH("Q4_K_attn_q_r0.bin"))) {
            dequantize_row_q4_K((const block_q4_K *) rd(PATH("Q4_K_attn_q_r0.bin"), 1296), yy, 2304);
            dot("Q4_K r0", yy, x, 2304);
        }
        if (exists(PATH("Q5_K_attn_k_r0.bin"))) {
            dequantize_row_q5_K((const block_q5_K *) rd(PATH("Q5_K_attn_k_r0.bin"), 1584), yy, 2304);
            dot("Q5_K r0", yy, x, 2304);
        }
        if (exists(PATH("IQ3_XXS_r0.bin"))) {
            dequantize_row_iq3_xxs((const block_iq3_xxs *) rd(PATH("IQ3_XXS_r0.bin"), 882), yy, 2304);
            dot("IQ3_XXS r0", yy, x, 2304);
        }
        if (exists(PATH("IQ4_XS_r0.bin"))) {
            dequantize_row_iq4_xs((const block_iq4_xs *) rd(PATH("IQ4_XS_r0.bin"), 1224), yy, 2304);
            dot("IQ4_XS r0", yy, x, 2304);
        }
        if (exists(PATH("IQ2_XXS_r0.bin"))) {
            dequantize_row_iq2_xxs((const block_iq2_xxs *) rd(PATH("IQ2_XXS_r0.bin"), 594), yy, 2304);
            dot("IQ2_XXS r0", yy, x, 2304);
        }
        if (exists(PATH("IQ2_XS_r0.bin"))) {
            dequantize_row_iq2_xs((const block_iq2_xs *) rd(PATH("IQ2_XS_r0.bin"), 666), yy, 2304);
            dot("IQ2_XS r0", yy, x, 2304);
        }
        if (exists(PATH("IQ2_S_r0.bin"))) {
            dequantize_row_iq2_s((const block_iq2_s *) rd(PATH("IQ2_S_r0.bin"), 738), yy, 2304);
            dot("IQ2_S r0", yy, x, 2304);
        }
    }

    if (exists(PATH("kc.bin"))) {
        char kx[1024], kv[1024], vx[1024], vv[1024];
        snprintf(kx, sizeof kx, "%s/kc.bin", dir);
        snprintf(kv, sizeof kv, "%s/kcache.bin", dir);
        snprintf(vx, sizeof vx, "%s/vr.bin", dir);
        snprintf(vv, sizeof vv, "%s/vcache.bin", dir);
        q4_cache_check("K", kx, kv);
        q4_cache_check("V", vx, vv);
    }
    return 0;
}
