"""Patch a llama.cpp b12810 tree so INKLING_ATTN_DUMP can accumulate query rows
across every prefill ubatch, instead of keeping only the single last ubatch.

Why: Attention Matching (arXiv 2602.16284) fits a per-key bias and a value refit
by least squares, which needs many reference queries per KV head. The stock dump
keeps one ubatch (128 tokens x 3 query heads = 384 queries/head). This patch
appends q for every ubatch to l<il>_qrows.bin and records (nt, n_kv, pos0) per
ubatch in l<il>_qrows.txt, so a 190K-token prefill yields ~60K rows.

The K/V/bias/index/mask dump still happens exactly once, on the ubatch whose last
position is >= INKLING_ATTN_DUMP_END_POS. With END_POS unset the old
single-shot behaviour is unchanged.

Usage: python patches/attn-dump-qrows.py <llama.cpp-root>
Idempotent: exits without writing if the marker is already present.
"""
import sys
import pathlib

MARK = "INKLING_ATTN_DUMP_QFULL"

STRUCT_OLD = """    int     il       = -1;
    int64_t n_kv     = 0;
    float   kq_scale = 0.0f;
    bool    pending  = false;
    bool    done     = false;
    std::string dir;
};"""

STRUCT_NEW = """    int     il       = -1;
    int64_t n_kv     = 0;
    int64_t pos0     = 0;
    int64_t nt       = 0;
    bool    kv_final = false;
    float   kq_scale = 0.0f;
    bool    pending  = false;
    bool    done     = false;
    std::string dir;
};"""

DUMP_OLD = """void llama_graph_attn_dump_now(void) {
    if (g_attn_dumps.empty()) {
        return;
    }
    char path[4096];
    snprintf(path, sizeof(path), "%s\\\\meta.txt", g_attn_dumps.front().dir.c_str());
    FILE * meta = fopen(path, "w");

    for (auto & d : g_attn_dumps) {
        if (!d.pending) {
            continue;
        }
        d.pending = false;

        char pre[32];
        snprintf(pre, sizeof(pre), "l%d_", d.il);
        if (dump_want("q")) { llama_graph_dump_tensor(d.dir, std::string(pre) + "q", d.q); }
        llama_graph_dump_tensor(d.dir, std::string(pre) + "k", d.k);
        llama_graph_dump_tensor(d.dir, std::string(pre) + "v", d.v);
        if (dump_want("b")) { llama_graph_dump_tensor(d.dir, std::string(pre) + "bias",  d.bias_table); }
        if (dump_want("i")) { llama_graph_dump_tensor(d.dir, std::string(pre) + "index", d.bias_indices); }
        if (dump_want("m")) { llama_graph_dump_tensor(d.dir, std::string(pre) + "mask",  d.mask); }

        if (meta) {
            fprintf(meta, "il=%d n_kv=%lld kq_scale=%.9g\\n",
                    d.il, (long long) d.n_kv, d.kq_scale);
        }
        fprintf(stderr, "DBG attn dump: done il=%d n_kv=%lld scale=%.6f\\n",
                d.il, (long long) d.n_kv, d.kq_scale);
    }
    if (meta) {
        fclose(meta);
    }
    g_attn_dumps.clear();
    g_attn_dump_done = true;
}"""

DUMP_NEW = """// append the f32 query rows of one ubatch to l<il>_qrows.bin
static void llama_graph_attn_dump_qrows(const std::string & dir, int il,
        const ggml_tensor * q, int64_t pos0, int64_t n_kv) {
    static FILE * f = nullptr;
    static std::string cur;
    char path[4096];
    snprintf(path, sizeof(path), "%s\\\\l%d_qrows.bin", dir.c_str(), il);
    if (!f || cur != path) {
        if (f) { fclose(f); }
        f = fopen(path, "ab");
        cur = path;
    }
    if (!f) {
        fprintf(stderr, "DBG attn dump: cannot open %s\\n", path);
        return;
    }
    const size_t n = ggml_nbytes(q);
    std::vector<uint8_t> buf(n);
    ggml_backend_tensor_get(q, buf.data(), 0, n);
    fwrite(buf.data(), 1, n, f);
    fflush(f);

    char ipath[4096];
    snprintf(ipath, sizeof(ipath), "%s\\\\l%d_qrows.txt", dir.c_str(), il);
    FILE * idx = fopen(ipath, "a");
    if (idx) {
        fprintf(idx, "%lld %lld %lld\\n", (long long) q->ne[2], (long long) n_kv, (long long) pos0);
        fclose(idx);
    }
}

void llama_graph_attn_dump_now(void) {
    if (g_attn_dumps.empty()) {
        return;
    }
    // END_POS may come from a file so the driver can tokenize first, then decide
    // which ubatch carries the final K/V, without a second model load.
    int64_t end_pos = -1;
    const char * epf = getenv("INKLING_ATTN_DUMP_END_POS_FILE");
    if (epf) {
        FILE * ef = fopen(epf, "r");
        if (ef) {
            long long v = -1;
            if (fscanf(ef, "%lld", &v) == 1) { end_pos = (int64_t) v; }
            fclose(ef);
        }
    }
    if (end_pos < 0) {
        const char * ep = getenv("INKLING_ATTN_DUMP_END_POS");
        end_pos = ep ? atoll(ep) : -1;
    }
    char path[4096];
    snprintf(path, sizeof(path), "%s\\\\meta.txt", g_attn_dumps.front().dir.c_str());

    bool any_kv = false;
    for (auto & d : g_attn_dumps) {
        if (!d.pending) {
            continue;
        }
        d.pending = false;

        char pre[32];
        snprintf(pre, sizeof(pre), "l%d_", d.il);
        llama_graph_attn_dump_qrows(d.dir, d.il, d.q, d.pos0, d.n_kv);

        const bool final_hit = end_pos < 0 || d.pos0 + d.nt - 1 >= end_pos;
        if (!final_hit || d.kv_final) {
            fprintf(stderr, "DBG attn dump: qrows il=%d nt=%lld pos0=%lld n_kv=%lld\\n",
                    d.il, (long long) d.nt, (long long) d.pos0, (long long) d.n_kv);
            continue;
        }
        d.kv_final = true;
        any_kv = true;

        FILE * meta = fopen(path, "w");
        if (dump_want("q")) { llama_graph_dump_tensor(d.dir, std::string(pre) + "q", d.q); }
        llama_graph_dump_tensor(d.dir, std::string(pre) + "k", d.k);
        llama_graph_dump_tensor(d.dir, std::string(pre) + "v", d.v);
        if (dump_want("b")) { llama_graph_dump_tensor(d.dir, std::string(pre) + "bias",  d.bias_table); }
        if (dump_want("i")) { llama_graph_dump_tensor(d.dir, std::string(pre) + "index", d.bias_indices); }
        if (dump_want("m")) { llama_graph_dump_tensor(d.dir, std::string(pre) + "mask",  d.mask); }

        if (meta) {
            fprintf(meta, "il=%d n_kv=%lld kq_scale=%.9g end_pos=%lld qrows=1\\n",
                    d.il, (long long) d.n_kv, d.kq_scale, (long long) end_pos);
            fclose(meta);
        }
        fprintf(stderr, "DBG attn dump: done il=%d n_kv=%lld scale=%.6f\\n",
                d.il, (long long) d.n_kv, d.kq_scale);
    }
    g_attn_dumps.clear();
    if (any_kv || end_pos < 0) {
        g_attn_dump_done = true;
    }
}"""

GATE_OLD = """    if (dump_dir && bias_table && !g_attn_dump_done &&
            dump_pos_ok && q->ne[2] > 1 && q->ne[2] <= 4096) {"""
GATE_NEW = """    static const bool qfull_gate = getenv("INKLING_ATTN_DUMP_QFULL") != nullptr;
    if (dump_dir && bias_table && (!g_attn_dump_done || qfull_gate) &&
            dump_pos_ok && q->ne[2] > 1 && q->ne[2] <= 4096) {"""

FILL_OLD = """            d.mask         = kq_mask;
            d.il           = il;
            d.n_kv         = k->ne[2];
            d.kq_scale     = kq_scale;"""
FILL_NEW = """            d.mask         = kq_mask;
            d.il           = il;
            d.n_kv         = k->ne[2];
            d.pos0         = (ubatch.pos && ubatch.n_tokens > 0) ? ubatch.pos[0] : 0;
            d.nt           = q->ne[2];
            d.kv_final     = false;
            d.kq_scale     = kq_scale;"""


def main() -> int:
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    src = root / "src" / "llama-graph.cpp"
    text = src.read_text(encoding="utf-8", errors="surrogateescape")
    if MARK in text:
        print("already patched")
        return 0
    for old, new in (
        (STRUCT_OLD, STRUCT_NEW),
        (DUMP_OLD, DUMP_NEW),
        (GATE_OLD, GATE_NEW),
        (FILL_OLD, FILL_NEW),
    ):
        if text.count(old) != 1:
            raise SystemExit(f"anchor not found exactly once: {old.splitlines()[0]!r}")
        text = text.replace(old, new)
    src.write_text(text, encoding="utf-8", errors="surrogateescape")
    print(f"patched {src}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
