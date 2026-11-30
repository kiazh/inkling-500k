// ref-logits-dump: dump llama.cpp logits for a fixed token prefix on CPU.
//
// Usage:
//   ref-logits-dump <model.gguf> <tokens.ids> <n_tokens> <out_prefix> [n_threads]
//
// <tokens.ids> is raw int32 little-endian token ids.
//
// Writes:
//   <out_prefix>.logits.f32   n_vocab float32 LE, logits at the last position
//   <out_prefix>.top32.tsv    rank, token id, logit, escaped token text
//   <out_prefix>.argmax.tsv   pos, token id, logit (top-1 at every position)
//   <out_prefix>.meta.json    build/model/context facts for the dump
//
// The whole 512-token prefix is decoded in one llama_decode call, matching a
// single-shot prefill. No BOS is inserted; the ids file is used verbatim.

#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::vector<llama_token> read_ids(const char * path, int n_tokens) {
    FILE * f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        exit(1);
    }
    std::vector<llama_token> ids(n_tokens);
    const size_t got = fread(ids.data(), sizeof(llama_token), n_tokens, f);
    fclose(f);
    if ((int) got != n_tokens) {
        fprintf(stderr, "short read: wanted %d ids, got %zu\n", n_tokens, got);
        exit(1);
    }
    return ids;
}

static std::string escape_json(const char * s) {    std::string out;
    for (const unsigned char * p = (const unsigned char *) s; *p; ++p) {
        switch (*p) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (*p < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", *p);
                    out += buf;
                } else {
                    out += (char) *p;
                }
        }
    }
    return out;
}

// one-line rendering of a token piece for TSV files
static std::string one_line(const char * s) {
    std::string out;
    for (const char * p = s; p && *p; ++p) {
        switch (*p) {
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:   out += *p;
        }
    }
    return out;
}

static std::string sha256_of(const char * path) {
    // shell out to certutil so the dumper does not need a crypto dependency
    std::string cmd = "certutil -hashfile \"";
    cmd += path;
    cmd += "\" SHA256";
    FILE * p = _popen(cmd.c_str(), "r");
    if (!p) {
        return "unavailable";
    }
    char line[512];
    std::string hash;
    int i = 0;
    while (fgets(line, sizeof(line), p)) {
        ++i;
        if (i == 2) {
            hash = line;
            while (!hash.empty() && (hash.back() == '\n' || hash.back() == '\r' || hash.back() == ' ')) {
                hash.pop_back();
            }
            hash.erase(0, hash.find_first_not_of(' '));
        }
    }
    _pclose(p);
    return hash.empty() ? "unavailable" : hash;
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <model.gguf> <tokens.ids> <n_tokens> <out_prefix> [n_threads]\n", argv[0]);
        return 1;
    }
    const char * model_path = argv[1];
    const char * ids_path   = argv[2];
    const int    n_tokens   = atoi(argv[3]);
    const char * out_prefix = argv[4];
    const int    n_threads  = argc > 5 ? atoi(argv[5]) : 6;
    const char * fa_arg     = argc > 6 ? argv[6] : "off";

    if (n_tokens <= 0) {
        fprintf(stderr, "n_tokens must be > 0\n");
        return 1;
    }

    std::vector<llama_token> ids = read_ids(ids_path, n_tokens);

    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
            fputs(text, stderr);
        }
    }, nullptr);

    llama_backend_init();

    // load ggml backend plugins (ggml-cpu-*.dll) from GGML_BACKEND_DIR or the exe dir
    if (const char * dir = getenv("GGML_BACKEND_DIR")) {
        ggml_backend_load_all_from_path(dir);
    } else {
        ggml_backend_load_all();
    }

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;      // CPU only

    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        fprintf(stderr, "failed to load model %s\n", model_path);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = n_tokens;
    cparams.n_batch         = n_tokens < 2048 ? n_tokens : 2048;
    cparams.n_ubatch        = cparams.n_batch;
    cparams.n_seq_max       = 1;
    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.offload_kqv     = false;
    cparams.no_perf         = true;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (strcmp(fa_arg, "on") == 0 || strcmp(fa_arg, "auto") == 0) {
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    }

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "failed to create context\n");
        return 1;
    }

    // Chunked decode: n_batch is capped so the compute buffer stays small while
    // the KV still grows to n_tokens, which is the thing under test.
    for (int base = 0; base < n_tokens; base += (int)cparams.n_batch) {
        const int nrem = n_tokens - base;
        const int n = nrem < (int)cparams.n_batch ? nrem : (int)cparams.n_batch;
        llama_batch_ext * batch = llama_batch_ext_init(ctx);
        if (!batch) {
            fprintf(stderr, "failed to create batch\n");
            return 1;
        }
        for (int i = 0; i < n; ++i) {
            const int gi = base + i;
            const int32_t idx = llama_batch_ext_add_token(batch, 0, ids[gi]);
            if (idx < 0) {
                fprintf(stderr, "batch add failed at %d: %d\n", gi, idx);
                return 1;
            }
            const llama_pos pos = gi;
            if (!llama_batch_ext_set_pos(batch, idx, &pos)) {
                fprintf(stderr, "set_pos failed at %d\n", gi);
                return 1;
            }
            llama_batch_ext_set_output_logits(batch, idx, true);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            fprintf(stderr, "llama_process failed at chunk %d\n", base);
            return 1;
        }
    }

    // ---- full logits at the last position ----
    // With chunked decode, logits are indexed within the LAST chunk only.
    const int last_off = (n_tokens - 1) % (int)cparams.n_batch;
    const float * last = llama_get_logits_ith(ctx, last_off);
    if (!last) {
        fprintf(stderr, "no logits at last position\n");
        return 1;
    }

    std::string p = out_prefix;
    {
        FILE * f = fopen((p + ".logits.f32").c_str(), "wb");
        fwrite(last, sizeof(float), n_vocab, f);
        fclose(f);
    }

    // ---- top-32 at the last position ----
    std::vector<int> order(n_vocab);
    for (int i = 0; i < n_vocab; ++i) order[i] = i;
    const int k = std::min(32, n_vocab);
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
        [last](int a, int b) { return last[a] > last[b]; });

    {
        FILE * f = fopen((p + ".top32.tsv").c_str(), "wb");
        fprintf(f, "rank\ttoken_id\tlogit\ttoken_text\ttoken_text_json_escaped\n");
        for (int r = 0; r < k; ++r) {
            const int id = order[r];
            const char * txt = llama_vocab_get_text(vocab, id);
            char piece[256] = {0};
            const int n_piece = llama_token_to_piece(vocab, id, piece, sizeof(piece) - 1, 0, false);
            if (n_piece > 0) {
                piece[n_piece] = '\0';
            } else {
                piece[0] = '\0';
            }
            fprintf(f, "%d\t%d\t%.9g\t%s\t%s\n", r + 1, id, last[id], one_line(piece).c_str(),
                    escape_json(txt ? txt : "").c_str());
        }
        fclose(f);
    }

    // ---- per-position top-1/top-2 series ----
    {
        FILE * f = fopen((p + ".argmax.tsv").c_str(), "wb");
        fprintf(f, "pos\ttop1_id\ttop1_logit\ttop2_id\ttop2_logit\tmargin\ttop1_text\n");
        // Chunked decode keeps only the LAST chunk's logits in the context, so the
        // series is emitted for that chunk with absolute positions restored.
        const int series_base = n_tokens - 1 - last_off;
        for (int i = 0; i <= last_off; ++i) {
            const float * row = llama_get_logits_ith(ctx, i);
            int b1 = 0, b2 = 0;
            float v1 = row[0], v2 = -INFINITY;
            for (int v = 1; v < n_vocab; ++v) {
                if (row[v] > v1) { v2 = v1; b2 = b1; v1 = row[v]; b1 = v; }
                else if (row[v] > v2) { v2 = row[v]; b2 = v; }
            }
            char piece[256] = {0};
            const int n_piece = llama_token_to_piece(vocab, b1, piece, sizeof(piece) - 1, 0, false);
            if (n_piece > 0) piece[n_piece] = '\0'; else piece[0] = '\0';
            for (char * c = piece; *c; ++c) {
                if (*c == '\t' || *c == '\n' || *c == '\r') *c = ' ';
            }
            fprintf(f, "%d\t%d\t%.9g\t%d\t%.9g\t%.9g\t%s\n", series_base + i, b1, v1, b2, v2, v1 - v2, one_line(piece).c_str());
        }
        fclose(f);
    }

    // ---- sanity + metadata ----
    int n_nan = 0, n_inf = 0;
    float vmin = last[0], vmax = last[0];
    for (int i = 0; i < n_vocab; ++i) {
        if (std::isnan(last[i])) ++n_nan;
        else if (std::isinf(last[i])) ++n_inf;
        else {
            vmin = std::min(vmin, last[i]);
            vmax = std::max(vmax, last[i]);
        }
    }

    {
        FILE * f = fopen((p + ".meta.json").c_str(), "wb");
        fprintf(f, "{\n");
        fprintf(f, "  \"model\": \"%s\",\n", escape_json(model_path).c_str());
        fprintf(f, "  \"model_sha256\": \"%s\",\n", sha256_of(model_path).c_str());
        fprintf(f, "  \"ids_file\": \"%s\",\n", escape_json(ids_path).c_str());
        fprintf(f, "  \"n_tokens\": %d,\n", n_tokens);
        fprintf(f, "  \"n_vocab\": %d,\n", n_vocab);
        fprintf(f, "  \"n_threads\": %d,\n", n_threads);
        fprintf(f, "  \"n_ctx\": %d,\n", (int) cparams.n_ctx);
        fprintf(f, "  \"n_batch\": %d,\n", (int) cparams.n_batch);
        fprintf(f, "  \"n_ubatch\": %d,\n", (int) cparams.n_ubatch);
        fprintf(f, "  \"flash_attn\": \"%s\",\n", fa_arg);
        fprintf(f, "  \"logit_min\": %.9g,\n", vmin);
        fprintf(f, "  \"logit_max\": %.9g,\n", vmax);
        fprintf(f, "  \"n_nan\": %d,\n", n_nan);
        fprintf(f, "  \"n_inf\": %d,\n", n_inf);
        fprintf(f, "  \"argmax_id\": %d,\n", order[0]);
        fprintf(f, "  \"argmax_logit\": %.9g,\n", last[order[0]]);
        fprintf(f, "  \"argmax_text\": \"%s\",\n", escape_json(llama_vocab_get_text(vocab, order[0])).c_str());
        fprintf(f, "  \"system_info\": \"%s\",\n", escape_json(llama_print_system_info()).c_str());
        fprintf(f, "  \"final_logit_softcapping\": 30.0\n");
        fprintf(f, "}\n");
        fclose(f);
    }

    printf("tokens=%d n_vocab=%d argmax=%d (%s) logit=%.6f min=%.4f max=%.4f nan=%d inf=%d\n",
           n_tokens, n_vocab, order[0], llama_vocab_get_text(vocab, order[0]),
           last[order[0]], vmin, vmax, n_nan, n_inf);

    // batch is per-chunk now; leaking one handle per chunk is fine for a short tool
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
