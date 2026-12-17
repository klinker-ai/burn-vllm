// Dump per-step logits from the patched llama.cpp quokka build.
//
// usage: llama_logits <model.gguf> <out.bin> <n_steps> <prompt> [kv=f16|f32] [allpos]
//
// <prompt> is either a comma-separated token-id list ("123,456,...") or text,
// which is tokenized with the model's own vocab (the ids are printed so the same
// run can be reproduced on the other engine).
//
// Dump format (little-endian): u32 rows, u32 vocab, then rows*vocab f32 values.
// Row 0 is the logits after the prompt prefill (last position); row i+1 is the
// logits after greedily generated token i was fed back. Raw pre-softmax logits.
//
// `allpos` additionally requests the logits of every prompt position (the
// modern equivalent of logits_all: set_output_logits on each batch entry) and
// writes them to "<out.bin>.allpos" in the same format, one row per prompt
// token in prompt order. <out.bin> itself is unchanged by the flag.
#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static bool parse_ids(const char * s, std::vector<llama_token> & out) {
    if (*s == '\0') return false;
    const char * p = s;
    while (*p) {
        if (*p != ',' && (*p < '0' || *p > '9')) return false;
        ++p;
    }
    p = s;
    while (*p) {
        char * end = nullptr;
        long v = strtol(p, &end, 10);
        if (end == p || v < 0) return false;
        out.push_back((llama_token) v);
        p = (*end == ',') ? end + 1 : end;
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s model.gguf out.bin n_steps prompt [kv=f16|f32] [allpos]\n", argv[0]);
        return 1;
    }
    const char * model_path = argv[1];
    const char * out_path   = argv[2];
    const int    n_steps    = atoi(argv[3]);
    const char * prompt     = argv[4];

    ggml_type kv_type = GGML_TYPE_F16;
    bool all_pos = false;
    for (int i = 5; i < argc; ++i) {
        if (strcmp(argv[i], "kv=f32") == 0) kv_type = GGML_TYPE_F32;
        else if (strcmp(argv[i], "kv=f16") == 0) kv_type = GGML_TYPE_F16;
        else if (strcmp(argv[i], "allpos") == 0) all_pos = true;
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 1; }
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> ids;
    if (!parse_ids(prompt, ids)) {
        const int n = -llama_tokenize(vocab, prompt, strlen(prompt), NULL, 0, true, true);
        ids.resize(n);
        llama_tokenize(vocab, prompt, strlen(prompt), ids.data(), ids.size(), true, true);
    }
    fprintf(stderr, "prompt ids (%zu):", ids.size());
    for (auto t : ids) fprintf(stderr, " %d", t);
    fprintf(stderr, "\n");

    const int n_prompt = (int) ids.size();
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = n_prompt + n_steps + 8;
    cparams.n_batch         = n_prompt;
    cparams.n_ubatch        = n_prompt;
    cparams.n_threads       = 32;
    cparams.n_threads_batch = 32;
    cparams.no_perf         = true;
    cparams.type_k          = kv_type;
    cparams.type_v          = kv_type;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) return 1;
    llama_set_n_threads(ctx, 32, 32);

    auto sparams = llama_sampler_chain_default_params();
    sparams.no_perf = true;
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

    std::vector<std::vector<float>> rows;
    std::vector<std::vector<float>> pos_rows;
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    llama_pos pos = 0;

    auto add = [&](const llama_token * t, int n, bool all) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch, 0, t[i]);
            const llama_pos p = pos + i;
            llama_batch_ext_set_pos(batch, idx, &p);
        }
        for (int i = 0; i < n; ++i) {
            if ((all || i == n - 1) && !llama_batch_ext_set_output_logits(batch, i, true)) {
                fprintf(stderr, "cannot request logits for batch index %d\n", i);
                exit(1);
            }
        }
        pos += n;
    };
    auto dump_last = [&]() {
        const float * l = llama_get_logits_ith(ctx, -1);
        if (!l) { fprintf(stderr, "no logits\n"); exit(1); }
        rows.emplace_back(l, l + n_vocab);
    };

    add(ids.data(), n_prompt, all_pos);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) return 1;
    if (all_pos) {
        for (int i = 0; i < n_prompt; ++i) {
            const float * l = llama_get_logits_ith(ctx, i);
            if (!l) { fprintf(stderr, "no logits for prompt position %d\n", i); exit(1); }
            pos_rows.emplace_back(l, l + n_vocab);
        }
    }
    dump_last();

    fprintf(stderr, "generated:");
    for (int i = 0; i < n_steps; ++i) {
        const llama_token next = llama_sampler_sample(smpl, ctx, -1);
        fprintf(stderr, " %d", next);
        if (llama_vocab_is_eog(vocab, next)) break;
        add(&next, 1, false);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) return 1;
        dump_last();
    }
    fprintf(stderr, "\n");

    auto write_dump = [&](const char * path, const std::vector<std::vector<float>> & r) {
        FILE * f = fopen(path, "wb");
        if (!f) { perror(path); exit(1); }
        const uint32_t n_rows = (uint32_t) r.size();
        const uint32_t u_vocab = (uint32_t) n_vocab;
        fwrite(&n_rows, sizeof(n_rows), 1, f);
        fwrite(&u_vocab, sizeof(u_vocab), 1, f);
        for (auto & row : r) fwrite(row.data(), sizeof(float), row.size(), f);
        fclose(f);
        fprintf(stderr, "wrote %u rows x %d vocab to %s (kv=%s)\n",
                n_rows, n_vocab, path, kv_type == GGML_TYPE_F32 ? "f32" : "f16");
    };
    write_dump(out_path, rows);
    if (all_pos) {
        const std::string all_path = std::string(out_path) + ".allpos";
        write_dump(all_path.c_str(), pos_rows);
    }

    llama_batch_ext_free(batch);
    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
