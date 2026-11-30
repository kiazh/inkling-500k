import io

p = 'scripts/ref-logits-dump.cpp'
s = open(p, encoding='utf-8').read()

s = s.replace('    cparams.n_batch         = n_tokens;',
              '    cparams.n_batch         = n_tokens < 2048 ? n_tokens : 2048;')
s = s.replace('    cparams.n_ubatch        = n_tokens;',
              '    cparams.n_ubatch        = cparams.n_batch;')

old = '''    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (!batch) {
        fprintf(stderr, "failed to create batch\\n");
        return 1;
    }
    for (int i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, ids[i]);
        if (idx < 0) {
            fprintf(stderr, "batch add failed at %d: %d\\n", i, idx);
            return 1;
        }
        const llama_pos pos = i;
        if (!llama_batch_ext_set_pos(batch, idx, &pos)) {
            fprintf(stderr, "set_pos failed at %d\\n", i);
            return 1;
        }
        // need every position for the per-position argmax series
        llama_batch_ext_set_output_logits(batch, idx, true);
    }

    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        fprintf(stderr, "llama_process failed\\n");
        return 1;
    }'''

new = '''    // Chunked decode: n_batch is capped so the compute buffer stays small while
    // the KV still grows to n_tokens, which is the thing under test.
    for (int base = 0; base < n_tokens; base += (int)cparams.n_batch) {
        const int nrem = n_tokens - base;
        const int n = nrem < (int)cparams.n_batch ? nrem : (int)cparams.n_batch;
        llama_batch_ext * batch = llama_batch_ext_init(ctx);
        if (!batch) {
            fprintf(stderr, "failed to create batch\\n");
            return 1;
        }
        for (int i = 0; i < n; ++i) {
            const int gi = base + i;
            const int32_t idx = llama_batch_ext_add_token(batch, 0, ids[gi]);
            if (idx < 0) {
                fprintf(stderr, "batch add failed at %d: %d\\n", gi, idx);
                return 1;
            }
            const llama_pos pos = gi;
            if (!llama_batch_ext_set_pos(batch, idx, &pos)) {
                fprintf(stderr, "set_pos failed at %d\\n", gi);
                return 1;
            }
            llama_batch_ext_set_output_logits(batch, idx, true);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            fprintf(stderr, "llama_process failed at chunk %d\\n", base);
            return 1;
        }
    }'''

assert old in s, 'anchor not found'
s = s.replace(old, new)
open(p, 'w', encoding='utf-8').write(s)
print('patched chunked decode')
