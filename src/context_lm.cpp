#include "swipe_decoder/context_lm.hpp"
#include "swipe_decoder/fp16_utils.hpp"
#include "swipe_decoder/layout.hpp"  // utf8_to_codepoints, utf8_encode_one, utf8_tolower
#include "swipe_decoder/vocab_hash.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#include <executorch/extension/threadpool/threadpool.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/platform/runtime.h>

using executorch::extension::Module;
using executorch::extension::TensorPtr;
using executorch::extension::from_blob;
using executorch::runtime::EValue;
using executorch::runtime::Error;

namespace swipe_decoder {

// fp16 -> fp32 through a 64k-entry table (built once), for the fp16 rows of tables.bin
static inline float half_to_float(uint16_t h) {
    static const std::vector<float> lut = [] {
        std::vector<float> t(65536);
        for (uint32_t i = 0; i < 65536; ++i) t[i] = fp16_to_fp32(static_cast<uint16_t>(i));
        return t;
    }();
    return lut[h];
}

struct ContextLMScorer::Impl {
    ContextLMMetadata metadata;
    std::unique_ptr<Module> module;

    std::unordered_map<std::string, int> word2id;
    std::unordered_map<std::string, int> word2id_lower;
    std::vector<std::string> id2word;

    // Embedding weights (extracted from PTE get_embeddings method)
    int emb_num_exact = 0;
    int emb_num_buckets = 0;
    int emb_embed_dim = 0;
    std::vector<float> exact_embed;  // [num_exact * embed_dim]; empty when exact_embed_ptr views the mapped file
    // FIX(german-swipe): the scoring table as it is read. Points into the memory-mapped .pte when
    // the table lies there as plain float32 (no 268 MiB heap copy for the German LM), otherwise at
    // exact_embed. Valid as long as `module` lives.
    const float* exact_embed_ptr = nullptr;
    // FIX(german-swipe): int8 tables ("tables.bin" next to the .pte, see load_q8_tables). The
    // .pte then holds only the network and its forward takes the context embeddings [1, L, E],
    // which build_embedded_context() computes from the int8 rows.
    bool q8 = false;
    void* q8_map = nullptr;
    size_t q8_size = 0;
    const int8_t* exact_q = nullptr;   // [num_exact * embed_dim]  (int8 rows), or
    const uint16_t* exact_h = nullptr; // [num_exact * embed_dim]  (fp16 rows, exact_scale unused)
    const float* exact_scale = nullptr; // [num_exact]
    const int8_t* hash_q = nullptr;    // [num_buckets * embed_dim]  (input side)
    const float* hash_scale = nullptr;  // [num_buckets]
    std::vector<float> embedded_buf;   // [L * E]
    std::vector<float> exact_bias;   // [num_exact]
    std::vector<float> hash_embed;   // [num_buckets * embed_dim]
    std::vector<float> hash_bias;    // [num_buckets]

    // Precomputed scores for all exact embeddings (h·emb + bias)
    // Reused across predict_topk calls (recomputed each call with new h)
    std::vector<float> exact_scores;

    int cfg_max_context_len = 0;
    int cfg_num_hashes = 0;
    bool loaded = false;

    // ---- "v4" vocabulary format (German cased LM) ---------------------------
    // Detected by vocab.txt line 1 == "<s>". Differences to the plain format:
    //   - context is normalised by normalise_context(): <s> sentence starts,
    //     ',' clause breaks, <num> numbers, words stripped of punctuation. It
    //     is never empty, so the LM also scores the first word of a text.
    //   - the vocabulary is cased ("Sie" and "sie" are separate rows); lookups
    //     try the word, its lowercase form, then a cased row of the same letters
    //   - lines "word<TAB>bin<TAB>logp" after the exact rows list dictionary
    //     words without a row of their own: score = score(<bin>) + logp
    // Must stay identical to lm4_tok.py / lm4_lib.py in futo-swipe-de.
    bool v4 = false;
    int v4_first_word_id = 0;     // rows below this are <s> , <num> <binN>
    int v4_bin_id0 = 0;
    struct TailEntry { uint64_t key; float logp; uint16_t bin; };
    std::vector<TailEntry> tail;  // sorted by key (wyhash of the word)

    // FIX(german-swipe): tail table inside the mapped tables.bin (sorted keys, parallel arrays),
    // used besides any tail lines of vocab.txt; keeps ~21 MB of entries off the heap.
    const uint64_t* q8_tail_key = nullptr;
    const float* q8_tail_logp = nullptr;
    const uint16_t* q8_tail_bin = nullptr;
    size_t q8_tail_n = 0;

    bool find_tail(const std::string& word, uint16_t& bin, float& logp) const {
        if (tail.empty() && q8_tail_n == 0) return false;
        uint64_t key = wyhash(word.data(), word.size());
        if (q8_tail_n) {
            const uint64_t* e = q8_tail_key + q8_tail_n;
            const uint64_t* k = std::lower_bound(q8_tail_key, e, key);
            if (k != e && *k == key) {
                size_t i = static_cast<size_t>(k - q8_tail_key);
                bin = q8_tail_bin[i]; logp = q8_tail_logp[i];
                return true;
            }
        }
        auto it = std::lower_bound(tail.begin(), tail.end(), key,
            [](const TailEntry& e, uint64_t k) { return e.key < k; });
        if (it == tail.end() || it->key != key) return false;
        bin = it->bin; logp = it->logp;
        return true;
    }

    static bool v4_is_letter(int cp) {
        return (cp >= '0' && cp <= '9') || (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')
            || (cp >= 0xC0 && cp < 0x250 && cp != 0xD7 && cp != 0xF7);
    }

    static bool v4_is_abbreviation(const std::string& lower) {
        static const char* const ABBR[] = {
            "ca", "bzw", "usw", "etc", "dr", "prof", "nr", "str", "evtl", "ggf", "inkl", "max", "min",
            "vgl", "zb", "bspw", "sog", "tel", "mio", "mrd", "st", "hr", "fr", "co", "ev", "ggfs",
            "zzgl", "exkl", "abs", "art", "bsp", "jh", "no", "vs", "mr", "mrs", "ms", "jr", "sr"};
        for (const char* a : ABBR) if (lower == a) return true;
        return false;
    }

    // Raw whitespace-separated context words (as typed) -> LM tokens.
    std::vector<std::string> normalise_context(const std::vector<std::string>& raw) const {
        std::vector<std::string> out;
        out.reserve(raw.size() + 2);
        out.emplace_back("<s>");
        for (const auto& word : raw) {
            auto cps = utf8_to_codepoints(word);
            for (auto& cp : cps) {
                if (cp == 0x2019 || cp == 0x2018 || cp == 0x60 || cp == 0xB4) cp = 0x27;
            }
            size_t n = cps.size(), i = 0, j = n;
            while (i < n && !v4_is_letter(cps[i])) ++i;
            while (j > i && !v4_is_letter(cps[j - 1])) --j;
            bool has_core = j > i, is_num = false, core_dot = false;
            std::string core;
            for (size_t k = i; k < j; ++k) {
                if (cps[k] >= '0' && cps[k] <= '9') is_num = true;
                if (cps[k] == '.') core_dot = true;
                utf8_encode_one(cps[k], core);
            }
            if (has_core) out.emplace_back(is_num ? "<num>" : core);
            bool stop = false, comma = false;
            for (size_t k = j; k < n; ++k) {
                if (cps[k] == '.' || cps[k] == '!' || cps[k] == '?' || cps[k] == 0x2026) stop = true;
                if (cps[k] == ',' || cps[k] == ';' || cps[k] == ':') comma = true;
            }
            if (stop) {
                bool abbr = (n - j) == 1 && cps[j] == '.' && has_core
                    && (core_dot || is_num || (j - i) == 1 || v4_is_abbreviation(utf8_tolower(core)));
                if (!abbr && out.back() != "<s>") out.emplace_back("<s>");
            } else if (comma) {
                if (out.back() != "<s>" && out.back() != ",") out.emplace_back(",");
            }
        }
        return out;
    }

    // Reusable buffers for context tensor data
    std::vector<int64_t> context_ids_buf;
    std::vector<int64_t> context_hashes_buf;

    // The keyboard decodes the same gesture repeatedly while it is being drawn,
    // each time with the same context: keep the last context vector.
    std::vector<std::string> cached_context;
    std::vector<float> cached_h;
    bool cache_valid = false;

    // Context vector for `context_words`, from the cache when the context is unchanged.
    bool context_vector(const std::vector<std::string>& context_words, std::vector<float>& h) {
        if (cache_valid && context_words == cached_context) {
            h = cached_h;
            return true;
        }
        int n_ctx = build_context_tensors(context_words);
        h.resize(emb_embed_dim);
        if (!run_backbone(h.data(), n_ctx)) return false;
        cached_context = context_words;
        cached_h = h;
        cache_valid = true;
        return true;
    }

    void cleanup() {
        module.reset();
        if (q8_map) { munmap(q8_map, q8_size); q8_map = nullptr; q8_size = 0; }
        q8_tail_n = 0; q8_tail_key = nullptr; q8_tail_logp = nullptr; q8_tail_bin = nullptr;
        q8 = false; exact_q = nullptr; exact_h = nullptr; hash_q = nullptr; exact_scale = nullptr; hash_scale = nullptr;
        loaded = false;
        cache_valid = false;
    }

    // Look up a word, returning (word_id, hash_indices)
    void lookup(const std::string& word, uint32_t& id_out,
                const uint32_t*& hashes_out, uint32_t* oov_buf,
                bool allow_lowercase_fallback = true) const {
        
        static uint32_t hash[MAX_HASHES];

        // FIX(german-swipe): resolution order (unchanged from before):
        //   1. exact entry                       word2id[word]
        //   2. cased entry by its lowercase form word2id_lower[lower(word)]
        // Only the control flow changed: the old code assigned a word2id_lower
        // iterator to `it` and compared it against word2id.end(), which is
        // undefined behaviour. There is deliberately no third step
        // word2id[lower(word)]: it would change English lookups (acronyms such
        // as WHO -> who). A vocab whose entries are lowercase must instead be
        // written in the dictionary's cased spelling (e.g. German 'Haus'), so
        // that step 2 resolves 'haus' and step 1 resolves 'Haus'.
        auto it = word2id.find(word);
        bool found = (it != word2id.end());
        int found_id = found ? it->second : 0;
        if (!found && allow_lowercase_fallback) {
            std::string lower = utf8_tolower(word);
            if (v4) {
                // cased vocabulary: 'Das' at a sentence start is the row 'das'
                auto it1 = word2id.find(lower);
                if (it1 != word2id.end()) {
                    found = true;
                    found_id = it1->second;
                }
            }
            if (!found) {
                auto it2 = word2id_lower.find(lower);
                if (it2 != word2id_lower.end()) {
                    found = true;
                    found_id = it2->second;
                }
            }
        }

        if (found) {
            id_out = static_cast<uint32_t>(found_id);
            hashes_out = oov_buf;
        } else {
            compute_hash_indices_wy(word.c_str(), word.length(), emb_num_buckets,
                                    hash, cfg_num_hashes);
            hashes_out = hash;
            id_out = emb_num_exact;
        }
    }

    // Build context tensors (right-padded: words at positions 0..N-1, OOV at N..L-1).
    // Returns the number of context words placed (clamped to L).
    int build_context_tensors(const std::vector<std::string>& raw_context_words) {
        int L = cfg_max_context_len;
        int K = cfg_num_hashes;
        std::vector<std::string> normalised;
        if (v4) normalised = normalise_context(raw_context_words);
        const std::vector<std::string>& context_words = v4 ? normalised : raw_context_words;

        std::fill(context_ids_buf.begin(), context_ids_buf.end(), 0);
        std::fill(context_hashes_buf.begin(), context_hashes_buf.end(), 0);

        // Take the last L words if context is longer than max_context_len
        int n_ctx = std::min(static_cast<int>(context_words.size()), L);
        int src_start = static_cast<int>(context_words.size()) - n_ctx;
        std::vector<uint32_t> oov_buf(K, 0);

        for (int i = 0; i < n_ctx; ++i) {
            uint32_t wid;
            const uint32_t* hashes;
            lookup(context_words[src_start + i], wid, hashes, oov_buf.data());
            context_ids_buf[i] = static_cast<int64_t>(wid);
            for (int k = 0; k < K; ++k) {
                context_hashes_buf[i * K + k] = static_cast<int64_t>(hashes[k]);
            }
        }

        return n_ctx;
    }

    // Run backbone to get context vector h [E] at position (context_len - 1).
    // PTE returns [1, L, E]; we index into the right position.
    // Returns nullptr on error.
    float* run_backbone(float* h_buf, int context_len) {
        int L = cfg_max_context_len;
        int K = cfg_num_hashes;
        int E = emb_embed_dim;

        // Position to read from the output — last valid context position
        int pos = std::max(0, context_len - 1);

        auto result = [&]() {
            if (q8) {
                build_embedded_context();
                auto t_x = from_blob(embedded_buf.data(), {1, L, E}, executorch::aten::ScalarType::Float);
                return module->forward({EValue(std::move(t_x))});
            }
            auto t_ctx_ids = from_blob(
                context_ids_buf.data(), {1, L},
                executorch::aten::ScalarType::Long);
            auto t_ctx_hashes = from_blob(
                context_hashes_buf.data(), {1, L, K},
                executorch::aten::ScalarType::Long);
            return module->forward({
                EValue(std::move(t_ctx_ids)),
                EValue(std::move(t_ctx_hashes)),
            });
        }();

        if (!result.ok()) {
            fprintf(stderr, "ContextLMScorer: Forward failed (err=0x%x)\n",
                    static_cast<unsigned>(result.error()));
            return nullptr;
        }

        auto& output_values = result.get();
        if (output_values.empty() || !output_values[0].isTensor()) {
            fprintf(stderr, "ContextLMScorer: Unexpected output format\n");
            return nullptr;
        }

        auto& out_tensor = output_values[0].toTensor();

        // Validate output shape [1, L, E]
        if (out_tensor.dim() != 3 || out_tensor.size(2) != E ||
            pos >= out_tensor.size(1)) {
            fprintf(stderr, "ContextLMScorer: Unexpected backbone output shape "
                    "(dim=%zu, expected [1, %d, %d], pos=%d)\n",
                    static_cast<size_t>(out_tensor.dim()), L, E, pos);
            return nullptr;
        }

        if (out_tensor.scalar_type() == executorch::aten::ScalarType::Half) {
            const uint16_t* fp16_ptr = out_tensor.const_data_ptr<uint16_t>();
            // Output is [1, L, E], index at [0, pos, :]
            fp16_ptr += pos * E;
            for (int i = 0; i < E; ++i) {
                h_buf[i] = fp16_to_fp32(fp16_ptr[i]);
            }
        } else {
            const float* ptr = out_tensor.const_data_ptr<float>();
            // Output is [1, L, E], index at [0, pos, :]
            std::memcpy(h_buf, ptr + pos * E, E * sizeof(float));
        }

        return h_buf;
    }

    // q8: the model's embed_context() in C++. id < num_exact: exact row (row 0 = padding, zero);
    // id == num_exact: mean of the K hashed bucket rows.
    void build_embedded_context() {
        const int L = cfg_max_context_len, K = cfg_num_hashes, E = emb_embed_dim;
        for (int i = 0; i < L; ++i) {
            float* x = embedded_buf.data() + static_cast<size_t>(i) * E;
            const int64_t id = context_ids_buf[i];
            if (id < emb_num_exact) {
                if (exact_h) {
                    const uint16_t* q = exact_h + static_cast<size_t>(id) * E;
                    for (int d = 0; d < E; ++d) x[d] = half_to_float(q[d]);
                } else {
                    const int8_t* q = exact_q + static_cast<size_t>(id) * E;
                    const float sc = exact_scale[id];
                    for (int d = 0; d < E; ++d) x[d] = sc * q[d];
                }
            } else {
                std::fill(x, x + E, 0.0f);
                for (int k = 0; k < K; ++k) {
                    int64_t b = context_hashes_buf[i * K + k];
                    if (b < 0 || b >= emb_num_buckets) continue;
                    const int8_t* q = hash_q + static_cast<size_t>(b) * E;
                    const float sc = hash_scale[b] / K;
                    for (int d = 0; d < E; ++d) x[d] += sc * q[d];
                }
            }
        }
    }

    // Score a single word given h. Returns h·emb(word) + bias(word).
    float score_word(const float* h, uint32_t word_id,
                     const uint32_t* hash_indices) const {
        int E = emb_embed_dim;
        float dot = 0.0f;
        float bias = 0.0f;

        if (static_cast<int>(word_id) < emb_num_exact) {
            // Exact embedding
            if (q8 && exact_h) {
                const uint16_t* q = exact_h + static_cast<size_t>(word_id) * E;
                for (int d = 0; d < E; ++d) dot += h[d] * half_to_float(q[d]);
            } else if (q8) {
                const int8_t* q = exact_q + static_cast<size_t>(word_id) * E;
                for (int d = 0; d < E; ++d) dot += h[d] * q[d];
                dot *= exact_scale[word_id];
            } else {
                const float* emb = exact_embed_ptr + static_cast<size_t>(word_id) * E;
                for (int d = 0; d < E; ++d) {
                    dot += h[d] * emb[d];
                }
            }
            bias = exact_bias[word_id];
        } else {
            // Hash embedding: sum over K hash functions
            int K = cfg_num_hashes;
            if (hash_embed.empty()) {
                // FIX(german-swipe): the exported scoring-side hash table was
                // all zeros (OOV abstention) and was dropped at load; the score
                // is then just the summed bucket biases (h . 0 = 0).
                float bias_only = 0.0f;
                for (int k = 0; k < K; ++k) {
                    uint32_t bucket = hash_indices[k];
                    if (static_cast<int>(bucket) >= emb_num_buckets) continue;
                    bias_only += hash_bias[bucket];
                }
                return bias_only;
            }
            std::vector<float> emb_sum(E, 0.0f);
            float bias_sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                uint32_t bucket = hash_indices[k];
                if (static_cast<int>(bucket) >= emb_num_buckets) continue;
                // one stored row: every bucket has the same scoring row (see extraction)
                const float* bucket_emb = hash_embed.data() +
                    (hash_embed.size() == static_cast<size_t>(E) ? 0 : static_cast<size_t>(bucket) * E);
                for (int d = 0; d < E; ++d) {
                    emb_sum[d] += bucket_emb[d];
                }
                bias_sum += hash_bias[bucket];
            }
            for (int d = 0; d < E; ++d) {
                dot += h[d] * emb_sum[d];
            }
            bias = bias_sum;
        }

        return dot + bias;
    }
};

// v4: score a candidate. Exact row, else tail entry (bin row + log p(word | bin)), each tried for
// the word and its lowercase form; a word known to neither (user dictionary, contacts) gets the
// model's out-of-vocabulary constant through the usual hash path.
static float v4_score_candidate(const ContextLMScorer::Impl& impl, const float* h,
                                const std::string& word) {
    std::string lower;
    for (int pass = 0; pass < 2; ++pass) {
        const std::string* w = &word;
        if (pass == 1) {
            lower = utf8_tolower(word);
            if (lower == word) break;
            w = &lower;
        }
        auto it = impl.word2id.find(*w);
        if (it != impl.word2id.end()) return impl.score_word(h, static_cast<uint32_t>(it->second), nullptr);
        uint16_t tbin; float tlogp;
        if (impl.find_tail(*w, tbin, tlogp)) {
            return impl.score_word(h, static_cast<uint32_t>(impl.v4_bin_id0 + tbin), nullptr) + tlogp;
        }
    }
    uint32_t hashes[MAX_HASHES];
    compute_hash_indices_wy(word.c_str(), word.length(), impl.emb_num_buckets, hashes, impl.cfg_num_hashes);
    return impl.score_word(h, static_cast<uint32_t>(impl.emb_num_exact), hashes);
}

ContextLMScorer::ContextLMScorer() : impl_(std::make_unique<Impl>()) {}
ContextLMScorer::~ContextLMScorer() = default;
ContextLMScorer::ContextLMScorer(ContextLMScorer&&) noexcept = default;
ContextLMScorer& ContextLMScorer::operator=(ContextLMScorer&&) noexcept = default;

// True if [p, p+bytes) lies inside one read-only file-backed mapping of this process (the
// memory-mapped .pte). Such memory stays valid while the Module (program + data loader) lives and
// is not touched by unloading a method.
static bool in_readonly_file_mapping(const void* p, size_t bytes) {
    FILE* f = std::fopen("/proc/self/maps", "r");
    if (!f) return false;
    const uintptr_t a = reinterpret_cast<uintptr_t>(p), b = a + bytes;
    char line[1024]; bool ok = false;
    while (std::fgets(line, sizeof line, f)) {
        unsigned long long lo = 0, hi = 0; char perms[8] = {0}; int name_at = 0;
        if (std::sscanf(line, "%llx-%llx %7s %*s %*s %*s %n", &lo, &hi, perms, &name_at) < 3) continue;
        if (a < lo || b > hi) continue;
        ok = perms[0] == 'r' && perms[1] == '-' && name_at > 0 && line[name_at] == '/';
        break;
    }
    std::fclose(f);
    return ok;
}

// ---- Extract embeddings from PTE get_embeddings method ----

static bool extract_embeddings_from_pte(
    Module& module,
    int& num_exact, int& num_buckets, int& embed_dim,
    std::vector<float>& exact_embed, std::vector<float>& exact_bias,
    std::vector<float>& hash_embed, std::vector<float>& hash_bias,
    const float*& exact_embed_view
) {
    auto load_err = module.load_method("get_embeddings");
    if (load_err != Error::Ok) {
        fprintf(stderr, "ContextLMScorer: Failed to load get_embeddings method (err=0x%x)\n",
                static_cast<unsigned>(load_err));
        return false;
    }

    auto result = module.execute("get_embeddings", std::vector<EValue>{});
    if (!result.ok()) {
        fprintf(stderr, "ContextLMScorer: get_embeddings execution failed (err=0x%x)\n",
                static_cast<unsigned>(result.error()));
        return false;
    }

    auto& outputs = result.get();
    if (outputs.size() < 4) {
        fprintf(stderr, "ContextLMScorer: get_embeddings returned %zu outputs (expected 4)\n",
                outputs.size());
        return false;
    }

    // Extract 4 tensors: exact_embed [T, E], exact_bias [T], hash_embed [B, E], hash_bias [B]
    for (int i = 0; i < 4; ++i) {
        if (!outputs[i].isTensor()) {
            fprintf(stderr, "ContextLMScorer: get_embeddings output %d is not a tensor\n", i);
            return false;
        }
    }

    auto& t_exact_embed = outputs[0].toTensor();
    auto& t_exact_bias = outputs[1].toTensor();
    auto& t_hash_embed = outputs[2].toTensor();
    auto& t_hash_bias = outputs[3].toTensor();

    num_exact = static_cast<int>(t_exact_embed.size(0));
    embed_dim = static_cast<int>(t_exact_embed.size(1));
    num_buckets = static_cast<int>(t_hash_embed.size(0));

    if (num_exact <= 0 || embed_dim <= 0 || num_buckets <= 0) {
        fprintf(stderr, "ContextLMScorer: Invalid embedding dimensions "
                "(exact=%d, dim=%d, buckets=%d)\n", num_exact, embed_dim, num_buckets);
        return false;
    }

    // Validate tensor element counts match expected sizes
    if (t_exact_embed.numel() != num_exact * embed_dim ||
        t_exact_bias.numel() != num_exact ||
        t_hash_embed.numel() != num_buckets * embed_dim ||
        t_hash_bias.numel() != num_buckets) {
        fprintf(stderr, "ContextLMScorer: Embedding tensor size mismatch\n");
        return false;
    }

    // Helper to copy tensor data, handling FP16 to FP32 conversion
    auto copy_tensor = [](const executorch::aten::Tensor& tensor,
                          std::vector<float>& out, int count) {
        out.resize(count);
        if (tensor.scalar_type() == executorch::aten::ScalarType::Half) {
            const uint16_t* src = tensor.const_data_ptr<uint16_t>();
            for (int i = 0; i < count; ++i) {
                out[i] = fp16_to_fp32(src[i]);
            }
        } else {
            const float* src = tensor.const_data_ptr<float>();
            std::memcpy(out.data(), src, count * sizeof(float));
        }
    };

    exact_embed_view = nullptr;
    if (t_exact_embed.scalar_type() == executorch::aten::ScalarType::Float &&
        in_readonly_file_mapping(t_exact_embed.const_data_ptr<float>(),
                                 static_cast<size_t>(num_exact) * embed_dim * sizeof(float))) {
        exact_embed_view = t_exact_embed.const_data_ptr<float>();
        fprintf(stderr, "ContextLMScorer: scoring table read from the mapped file (no copy)\n");
    } else {
        copy_tensor(t_exact_embed, exact_embed, num_exact * embed_dim);
    }
    copy_tensor(t_exact_bias, exact_bias, num_exact);
    copy_tensor(t_hash_embed, hash_embed, num_buckets * embed_dim);
    copy_tensor(t_hash_bias, hash_bias, num_buckets);

    // FIX(german-swipe): the German LM exports an all-zero scoring-side
    // hash table (OOV abstention: hash_embed.weight * 0.0). Keeping it costs
    // num_buckets*embed_dim*4 bytes (128 MiB for 131072x256) for a dot
    // product that is always 0. Drop it; score_word() then uses the biases.
    bool hash_all_zero = std::all_of(hash_embed.begin(), hash_embed.end(),
                                     [](float v) { return v == 0.0f; });
    if (hash_all_zero) {
        std::vector<float>().swap(hash_embed);
        fprintf(stderr, "ContextLMScorer: scoring-side hash table is all zeros; "
                        "dropped it (bias-only OOV scoring)\n");
    }

    // FIX(german-swipe): with a calibrated level (unknown_follows_level) every row of the
    // scoring-side hash table is the same vector u/K. Keep one row instead of num_buckets
    // copies (32 MiB for 32768x256); score_word() reads row 0 for every bucket then.
    if (!hash_embed.empty() && num_buckets > 1) {
        bool same = true;
        for (size_t b = 1; same && b < static_cast<size_t>(num_buckets); ++b)
            same = std::memcmp(hash_embed.data(), hash_embed.data() + b * embed_dim,
                               embed_dim * sizeof(float)) == 0;
        if (same) {
            hash_embed.resize(embed_dim);
            hash_embed.shrink_to_fit();
            fprintf(stderr, "ContextLMScorer: scoring-side hash rows are identical; kept one\n");
        }
    }

    fprintf(stderr, "ContextLMScorer: Extracted embeddings from PTE "
            "(exact=[%d, %d], hash=[%d, %d])\n",
            num_exact, embed_dim, num_buckets, embed_dim);

    return true;
}

// ---- Public API ----

// Prepare the PTE side of ContextLMScorer: runtime init, module load,
// embedding extraction, forward-method load, max_context_len derivation.
// Leaves impl in a state where impl->vocab has NOT been built yet.
// ---- int8 tables (written by 20_export_lm4.py --int8-tables) ----
// Little-endian file: magic "LM4Q", then uint32 version (3), num_exact N, num_buckets B,
// embed_dim E, num_hashes K, score_rows R (1 or B), the byte offsets of the sections
// exact_scale f32[N], exact_bias f32[N], hash_scale f32[B], score_hash_bias f32[B],
// score_hash_rows f32[R*E], exact_q i8[N*E], hash_q i8[B*E], then the tail size T and the
// offsets of tail_key u64[T] (wyhash of the word, ascending), tail_logp f32[T], tail_bin u16[T],
// and exact_dtype (0: exact rows int8, row = scale * q; 1: exact rows fp16 [N*E], scales unused).
// Hash rows are always int8.
static bool load_q8_tables(ContextLMScorer::Impl& impl, const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat st {};
    if (fstat(fd, &st) != 0 || st.st_size < 64) { ::close(fd); return false; }
    size_t size = static_cast<size_t>(st.st_size);
    void* map = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (map == MAP_FAILED) return false;
    const char* base = static_cast<const char*>(map);
    uint32_t hd[18];
    std::memcpy(hd, base + 4, sizeof hd);
    const uint32_t N = hd[1], B = hd[2], E = hd[3], K = hd[4], R = hd[5];
    const uint32_t* off = hd + 6;   // 7 offsets
    auto fail = [&](const char* why) {
        fprintf(stderr, "ContextLMScorer: bad tables file %s (%s)\n", path.c_str(), why);
        munmap(map, size);
        return false;
    };
    if (std::memcmp(base, "LM4Q", 4) != 0 || hd[0] != 3 || hd[17] > 1) return fail("magic/version");
    if (N == 0 || B == 0 || E == 0 || K == 0 || K > MAX_HASHES || (R != 1 && R != B)) return fail("sizes");
    const bool exact_fp16 = hd[17] == 1;
    const uint64_t need[7] = {4ull * N, 4ull * N, 4ull * B, 4ull * B, 4ull * R * E,
                              (exact_fp16 ? 2ull : 1ull) * N * E, 1ull * B * E};
    for (int i = 0; i < 7; ++i)
        if (off[i] % 4 != 0 || static_cast<uint64_t>(off[i]) + need[i] > size) return fail("section bounds");
    const uint32_t T = hd[13], *toff = hd + 14;
    const uint64_t tneed[3] = {8ull * T, 4ull * T, 2ull * T};
    for (int i = 0; i < 3 && T; ++i)
        if (toff[i] % 8 != 0 || static_cast<uint64_t>(toff[i]) + tneed[i] > size) return fail("tail bounds");
    impl.q8_map = map; impl.q8_size = size; impl.q8 = true;
    impl.emb_num_exact = static_cast<int>(N);
    impl.emb_num_buckets = static_cast<int>(B);
    impl.emb_embed_dim = static_cast<int>(E);
    impl.cfg_num_hashes = static_cast<int>(K);
    impl.exact_scale = reinterpret_cast<const float*>(base + off[0]);
    const float* eb = reinterpret_cast<const float*>(base + off[1]);
    impl.exact_bias.assign(eb, eb + N);
    impl.hash_scale = reinterpret_cast<const float*>(base + off[2]);
    const float* hb = reinterpret_cast<const float*>(base + off[3]);
    impl.hash_bias.assign(hb, hb + B);
    const float* hr = reinterpret_cast<const float*>(base + off[4]);
    impl.hash_embed.assign(hr, hr + static_cast<size_t>(R) * E);
    if (std::all_of(impl.hash_embed.begin(), impl.hash_embed.end(), [](float v) { return v == 0.0f; }))
        std::vector<float>().swap(impl.hash_embed);
    if (exact_fp16) impl.exact_h = reinterpret_cast<const uint16_t*>(base + off[5]);
    else impl.exact_q = reinterpret_cast<const int8_t*>(base + off[5]);
    impl.hash_q = reinterpret_cast<const int8_t*>(base + off[6]);
    impl.q8_tail_n = T;
    if (T) {
        impl.q8_tail_key = reinterpret_cast<const uint64_t*>(base + toff[0]);
        impl.q8_tail_logp = reinterpret_cast<const float*>(base + toff[1]);
        impl.q8_tail_bin = reinterpret_cast<const uint16_t*>(base + toff[2]);
    }
    fprintf(stderr, "ContextLMScorer: tables %s (exact=[%u, %u] %s, hash=[%u, %u] int8, tail %u, %zu bytes, mapped)\n",
            path.c_str(), N, E, exact_fp16 ? "fp16" : "int8", B, E, T, size);
    return true;
}

static bool prepare_pte(ContextLMScorer::Impl& impl, const std::string& pte_path,
                        int num_threads) {
    executorch::runtime::runtime_init();

    if (num_threads > 0) {
        auto* tp = executorch::extension::threadpool::get_threadpool();
        if (tp) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
            tp->_unsafe_reset_threadpool(num_threads);
#pragma GCC diagnostic pop
        }
    }

    impl.module = std::make_unique<Module>(pte_path, Module::LoadMode::Mmap);

    const std::string tables_path = pte_path.substr(0, pte_path.find_last_of('/') + 1) + "tables.bin";
    if (access(tables_path.c_str(), R_OK) == 0) {
        if (!load_q8_tables(impl, tables_path)) return false;
        auto load_err = impl.module->load_forward();
        if (load_err != Error::Ok) {
            fprintf(stderr, "ContextLMScorer: Failed to load forward method '%s' (err=0x%x)\n",
                    pte_path.c_str(), static_cast<unsigned>(load_err));
            return false;
        }
        auto meta = impl.module->method_meta("forward");
        if (!meta.ok()) return false;
        auto in = meta->input_tensor_meta(0);
        if (!in.ok() || in->sizes().size() != 3 || in->sizes()[2] != impl.emb_embed_dim) {
            fprintf(stderr, "ContextLMScorer: forward input is not [1, L, %d] (int8 tables)\n", impl.emb_embed_dim);
            return false;
        }
        impl.cfg_max_context_len = in->sizes()[1];
        impl.embedded_buf.assign(static_cast<size_t>(impl.cfg_max_context_len) * impl.emb_embed_dim, 0.0f);
        return true;
    }

    if (!extract_embeddings_from_pte(
            *impl.module,
            impl.emb_num_exact, impl.emb_num_buckets, impl.emb_embed_dim,
            impl.exact_embed, impl.exact_bias,
            impl.hash_embed, impl.hash_bias, impl.exact_embed_ptr)) {
        return false;
    }
    if (!impl.exact_embed_ptr) impl.exact_embed_ptr = impl.exact_embed.data();

    // FIX(german-swipe): get_embeddings is only needed once. Its planned
    // memory (128.5 MiB for the German LM) stays allocated while the method is
    // loaded; the outputs were copied and the result EValues are out of scope
    // here, so unload it.
    impl.module->unload_method("get_embeddings");

    auto load_err = impl.module->load_forward();
    if (load_err != Error::Ok) {
        fprintf(stderr, "ContextLMScorer: Failed to load forward method '%s' (err=0x%x)\n",
                pte_path.c_str(), static_cast<unsigned>(load_err));
        return false;
    }

    auto meta = impl.module->method_meta("forward");
    if (!meta.ok()) {
        fprintf(stderr, "ContextLMScorer: Cannot read forward method metadata\n");
        return false;
    }
    auto input_meta = meta->input_tensor_meta(0);
    if (!input_meta.ok() || input_meta->sizes().size() < 2) {
        fprintf(stderr, "ContextLMScorer: Cannot read forward input tensor shape\n");
        return false;
    }
    impl.cfg_max_context_len = input_meta->sizes()[1];

    // Derive the hash count from the model rather than assuming 2. The second
    // forward input is context_hashes [1, L, K], so the exported graph already
    // states how many buckets per word it was trained with. Hard-coding this
    // would tie every context LM to the same K — the English hungry_jellyfish
    // uses 2, and a model trained with more would be silently misread.
    auto hash_meta = meta->input_tensor_meta(1);
    if (hash_meta.ok() && hash_meta->sizes().size() >= 3) {
        impl.cfg_num_hashes = hash_meta->sizes()[2];
    } else {
        fprintf(stderr, "ContextLMScorer: cannot read hash input shape, "
                        "falling back to 2\n");
        impl.cfg_num_hashes = 2;
    }

    return true;
}

// Finish setup after vocab has been built: fallback map + buffers.
static void finalize_after_vocab(ContextLMScorer::Impl& impl) {
    impl.exact_scores.resize(impl.emb_num_exact);
    int L = impl.cfg_max_context_len;
    int K = impl.cfg_num_hashes;
    impl.context_ids_buf.resize(L);
    impl.context_hashes_buf.resize(L * K);
    impl.loaded = true;
}

bool ContextLMScorer::load(
    const std::string& pte_path,
    const std::string& vocab_path,
    int num_threads
) {
    impl_->cleanup();
    
    std::string meta_path = metadata_path_for(pte_path);
    if (!load_contextlm_metadata(meta_path, impl_->metadata)) {
        fprintf(stderr, "ContextLMScorer: no metadata.json at '%s'!\n", meta_path.c_str());
        return false;
    }

    if(impl_->metadata.kind != "contextlm") {
        fprintf(stderr, "ContextLMScorer: wrong metadata loaded! it's for kind '%s'...\n",
            impl_->metadata.kind.c_str());
        return false;
    }

    if (!prepare_pte(*impl_, pte_path, num_threads)) {
        impl_->cleanup();
        return false;
    }

    std::ifstream file(vocab_path);
    if (!file.is_open()) {
        fprintf(stderr, "ContextLMScorer: Failed to open vocab '%s'\n",
            vocab_path.c_str());
        impl_->cleanup();
        return false;
    }

    impl_->word2id.clear();
    impl_->word2id_lower.clear();
    impl_->id2word.clear();
    impl_->id2word.emplace_back("<OOV>");
    impl_->tail.clear();
    impl_->v4 = false;
    impl_->v4_first_word_id = 0;
    impl_->v4_bin_id0 = 0;
    
    std::string word;
    std::size_t line_idx = 0;
    while (std::getline(file, word)) {
        if (!word.empty() && word.back() == '\r') {
            word.pop_back();
        }

        if (line_idx == 0 && word == "<s>") impl_->v4 = true;

        if (impl_->v4) {
            size_t tab = word.find('\t');
            if (tab != std::string::npos) {
                // tail entry: word <TAB> bin <TAB> logp
                size_t tab2 = word.find('\t', tab + 1);
                if (tab2 == std::string::npos) continue;
                Impl::TailEntry e;
                e.key = wyhash(word.data(), tab);
                e.bin = static_cast<uint16_t>(std::atoi(word.c_str() + tab + 1));
                e.logp = static_cast<float>(std::atof(word.c_str() + tab2 + 1));
                impl_->tail.push_back(e);
                continue;
            }
            int id = static_cast<int>(line_idx + 1);
            impl_->word2id.emplace(word, id);
            if (word == "<bin0>") impl_->v4_bin_id0 = id;
            if (!word.empty() && word[0] != '<') {
                if (impl_->v4_first_word_id == 0 && word != ",") impl_->v4_first_word_id = id;
                std::string lowered = utf8_tolower(word);
                // rows are ordered by frequency: the first cased spelling wins
                if (lowered != word) impl_->word2id_lower.emplace(lowered, id);
            }
            impl_->id2word.emplace_back(word);
            ++line_idx;
            continue;
        }
        
        impl_->word2id[word] = line_idx + 1;

        std::string lowered = utf8_tolower(word);
        if(lowered != word) {
            impl_->word2id_lower[lowered] = line_idx + 1;
        }
        impl_->id2word.emplace_back(word);
        
        ++line_idx;
    }

    if (impl_->v4) {
        std::sort(impl_->tail.begin(), impl_->tail.end(),
                  [](const Impl::TailEntry& a, const Impl::TailEntry& b) { return a.key < b.key; });
        impl_->tail.shrink_to_fit();
        fprintf(stderr, "ContextLMScorer: v4 vocabulary (%zu rows, %zu tail words, first word row %d)\n",
                impl_->id2word.size(), impl_->tail.size(), impl_->v4_first_word_id);
    }
    
    finalize_after_vocab(*impl_);
    return true;
}

bool ContextLMScorer::is_loaded() const {
    return impl_->loaded;
}

std::vector<float> ContextLMScorer::score(
    const std::vector<std::string>& context_words,
    const std::vector<std::string>& candidate_words
) {
    if (!impl_->loaded || candidate_words.empty()) {
        return {};
    }

    int E = impl_->emb_embed_dim;
    int K = impl_->cfg_num_hashes;

    // Run backbone (or reuse the vector of an unchanged context)
    std::vector<float> h(E);
    if (!impl_->context_vector(context_words, h)) {
        return {};
    }

    // Score each candidate via C++ dot product
    int n = static_cast<int>(candidate_words.size());
    std::vector<float> scores(n);
    std::vector<uint32_t> oov_buf(K, 0);

    for (int i = 0; i < n; ++i) {
        if (impl_->v4) {
            scores[i] = v4_score_candidate(*impl_, h.data(), candidate_words[i]);
            continue;
        }
        uint32_t wid;
        const uint32_t* hashes;
        impl_->lookup(candidate_words[i], wid, hashes, oov_buf.data());
        scores[i] = impl_->score_word(h.data(), wid, hashes);
    }

    return scores;
}

std::vector<std::pair<std::string, float>> ContextLMScorer::predict_topk(
    const std::vector<std::string>& context_words,
    int k
) {
    if (!impl_->loaded || k <= 0) {
        return {};
    }

    int E = impl_->emb_embed_dim;
    int T = impl_->emb_num_exact;
    k = std::min(k, T);

    // Run backbone
    int n_ctx = impl_->build_context_tensors(context_words);
    std::vector<float> h(E);
    if (!impl_->run_backbone(h.data(), n_ctx)) {
        return {};
    }

    // Score all exact embeddings: h·emb[i] + bias[i] for i in 1..T-1
    // Skip index 0 (<oov>) — not a real prediction target.
    // This is a dense matmul: [1, E] × [E, T] + [T] -> [T]
    float* scores = impl_->exact_scores.data();

    scores[0] = -1e30f;  // Ensure <oov> never appears in top-k
    for (int i = 1; i < T; ++i) {
        scores[i] = impl_->score_word(h.data(), static_cast<uint32_t>(i), nullptr);
    }
    // v4: <s> , <num> and the tail bins are not words
    for (int i = 1; i < impl_->v4_first_word_id && i < T; ++i) scores[i] = -1e30f;

    // Partial sort for top-k (starting from index 1 to skip <oov>)
    int n_candidates = T - 1;
    k = std::min(k, n_candidates);
    std::vector<int> indices(n_candidates);
    std::iota(indices.begin(), indices.end(), 1);  // 1..T-1

    std::partial_sort(indices.begin(), indices.begin() + k, indices.end(),
        [scores](int a, int b) {
            return scores[a] > scores[b];
        });

    std::vector<std::pair<std::string, float>> result;
    result.reserve(k);
    for (int i = 0; i < k; ++i) {
        int idx = indices[i];
        const std::string& word = (idx < static_cast<int>(impl_->id2word.size()))
            ? impl_->id2word[idx] : "";
        if (!word.empty()) {
            result.emplace_back(word, scores[idx]);
        }
    }

    return result;
}

ContextLMScorer::WordLookup ContextLMScorer::lookup_word(const std::string& word, bool allow_lowercase_fallback) const {
    WordLookup result;
    result.word_id = 0;
    result.hash_indices.resize(impl_->cfg_num_hashes, 0);
    result.is_exact = false;

    if (!impl_->loaded) return result;

    std::vector<uint32_t> oov_buf(impl_->cfg_num_hashes, 0);
    uint32_t wid;
    const uint32_t* hashes;
    impl_->lookup(word, wid, hashes, oov_buf.data(), allow_lowercase_fallback);

    result.word_id = wid;
    for (int k = 0; k < impl_->cfg_num_hashes; ++k) {
        result.hash_indices[k] = hashes[k];
    }

    result.is_exact = wid != impl_->emb_num_exact;
    return result;
}

bool ContextLMScorer::scores_empty_context() const {
    return impl_->loaded && impl_->v4;
}

int ContextLMScorer::embed_dim() const {
    return impl_->emb_embed_dim;
}

int ContextLMScorer::num_exact() const {
    return impl_->emb_num_exact;
}

int ContextLMScorer::num_buckets() const {
    return impl_->emb_num_buckets;
}

const ContextLMMetadata& ContextLMScorer::metadata() const {
    return impl_->metadata;
}

}  // namespace swipe_decoder
