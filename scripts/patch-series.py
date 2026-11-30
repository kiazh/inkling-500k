p = 'scripts/ref-logits-dump.cpp'
s = open(p, encoding='utf-8').read()

old = '''        for (int i = 0; i < n_tokens; ++i) {
            const float * row = llama_get_logits_ith(ctx, i);'''

new = '''        // Chunked decode keeps only the LAST chunk's logits in the context, so the
        // series is emitted for that chunk with absolute positions restored.
        const int series_base = n_tokens - 1 - last_off;
        for (int i = 0; i <= last_off; ++i) {
            const float * row = llama_get_logits_ith(ctx, i);'''

assert old in s
s = s.replace(old, new)

s = s.replace('fprintf(f, "%d\\t%d\\t%.9g\\t%d\\t%.9g\\t%.9g\\t%s\\n", i,',
              'fprintf(f, "%d\\t%d\\t%.9g\\t%d\\t%.9g\\t%.9g\\t%s\\n", series_base + i,')

open(p, 'w', encoding='utf-8').write(s)
print('patched series to last-chunk with absolute positions')
