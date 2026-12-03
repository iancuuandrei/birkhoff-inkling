// Zero-dependency C++20 + OpenMP native acceleration engine for Birkhoff-Loop.
//
// Routines:
//   1. engram_hash_batch      — Bit-exact CPU multi-head causal rolling N-gram prime hasher
//                               (matches PyTorch EngramMemory.lookup for async host prefetching)
//   2. generate_multihop_batch — OpenMP-parallel xoshiro256++ Hamiltonian cycle generator
//   3. paired_block_bootstrap — OpenMP-parallel moving-block bootstrap for NLL delta CI / p-value
//   4. audit_binary_shard     — Fast OpenMP uint16 shard verifier (vocab bounds, EOT docs, entropy)
//
// Build: python native/build_native.py --force

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(_WIN32)
#define BI_EXPORT extern "C" __declspec(dllexport)
#else
#define BI_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

// Fast, high-quality 64-bit PRNG (SplitMix64 seeder + xoshiro256++)
struct Xoshiro256PP {
    uint64_t s[4];

    static inline uint64_t splitmix64(uint64_t& x) {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    explicit Xoshiro256PP(uint64_t seed) {
        uint64_t x = seed;
        for (int i = 0; i < 4; ++i) s[i] = splitmix64(x);
    }

    static inline uint64_t rotl(const uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    inline uint64_t next() {
        const uint64_t result = rotl(s[0] + s[3], 23) + s[0];
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    inline uint64_t bounded(uint64_t bound) {
        return next() % bound;
    }
};

// Exact Euclidean modulo matching PyTorch `% table_size` on signed int64 (always in [0, m-1])
static inline int64_t py_mod(int64_t a, int64_t m) {
    int64_t r = a % m;
    return (r < 0) ? (r + m) : r;
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. Bit-Exact Multi-Head Causal Engram Rolling Prime Hasher
// ---------------------------------------------------------------------------
// Computes global embedding indices [B, T, total_heads] identically to PyTorch
// EngramMemory.lookup(), enabling ultra-fast host-CPU async prefetching.
BI_EXPORT void engram_hash_batch(
    const int64_t* token_ids,     // [B * T]
    const int64_t* canonical_map, // [vocab_size]
    int64_t vocab_size,
    const int64_t* hash_mults,    // [total_heads * max_order]
    const int64_t* hash_active,   // [total_heads * max_order]
    const int64_t* head_offsets,  // [total_heads]
    int64_t B,
    int64_t T,
    int64_t total_heads,
    int64_t max_order,
    int64_t table_size,
    int64_t* out_indices          // [B * T * total_heads]
) {
    constexpr int64_t kMix = 1315423911LL;

#pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < B; ++b) {
        const int64_t* seq_in = token_ids + b * T;
        // Pre-canonicalize sequence once per batch row into L1 cache
        std::vector<int64_t> canon(static_cast<size_t>(T));
        for (int64_t t = 0; t < T; ++t) {
            int64_t tid = seq_in[t];
            if (tid < 0) tid = 0;
            if (tid >= vocab_size) tid = vocab_size - 1;
            canon[static_cast<size_t>(t)] = canonical_map[tid];
        }

        int64_t* out_b = out_indices + b * T * total_heads;
        for (int64_t t = 0; t < T; ++t) {
            int64_t* out_bt = out_b + t * total_heads;
            for (int64_t h = 0; h < total_heads; ++h) {
                int64_t acc = 0;
                const int64_t* mult_h = hash_mults + h * max_order;
                const int64_t* act_h = hash_active + h * max_order;
                for (int64_t s = 0; s < max_order; ++s) {
                    if (act_h[s] != 0) {
                        const int64_t c_val = (t >= s) ? canon[static_cast<size_t>(t - s)] : 0;
                        // Wrapping int64 multiply + add matching PyTorch int64 semantics
                        const uint64_t u_acc = static_cast<uint64_t>(acc) * static_cast<uint64_t>(kMix);
                        const uint64_t u_tok = static_cast<uint64_t>(c_val + 1) * static_cast<uint64_t>(mult_h[s]);
                        const int64_t combined = static_cast<int64_t>(u_acc + u_tok);
                        acc = py_mod(combined, table_size);
                    }
                }
                if (acc < 0) acc = 0;
                if (acc >= table_size) acc = table_size - 1;
                out_bt[h] = acc + head_offsets[h];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. OpenMP-Parallel Synthetic Multi-Hop Pointer-Chasing Batch Generator
// ---------------------------------------------------------------------------
BI_EXPORT void generate_multihop_batch_cpp(
    int64_t batch_size,
    int64_t num_nodes,
    int64_t hops,
    int64_t vocab_offset,
    int64_t sep_token,
    int64_t arrow_token,
    int64_t query_token,
    int64_t answer_token,
    uint64_t seed,
    int64_t* out_x,  // [batch_size * (4 * num_nodes + 3)]
    int64_t* out_y   // [batch_size * (4 * num_nodes + 3)]
) {
    const int64_t seq_x_len = 4 * num_nodes + 3;

#pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < batch_size; ++b) {
        Xoshiro256PP rng(seed + static_cast<uint64_t>(b) * 0x9e3779b97f4a7c15ULL + 1ULL);

        std::vector<int64_t> perm(static_cast<size_t>(num_nodes));
        std::vector<int64_t> nxt(static_cast<size_t>(num_nodes));
        std::vector<int64_t> order(static_cast<size_t>(num_nodes));
        for (int64_t i = 0; i < num_nodes; ++i) {
            perm[static_cast<size_t>(i)] = i;
            order[static_cast<size_t>(i)] = i;
        }
        // Fisher-Yates shuffle for random Hamiltonian cycle & edge emission order
        for (int64_t i = num_nodes - 1; i > 0; --i) {
            int64_t j = static_cast<int64_t>(rng.bounded(static_cast<uint64_t>(i + 1)));
            std::swap(perm[static_cast<size_t>(i)], perm[static_cast<size_t>(j)]);
            int64_t j2 = static_cast<int64_t>(rng.bounded(static_cast<uint64_t>(i + 1)));
            std::swap(order[static_cast<size_t>(i)], order[static_cast<size_t>(j2)]);
        }
        for (int64_t i = 0; i < num_nodes; ++i) {
            nxt[static_cast<size_t>(perm[static_cast<size_t>(i)])] =
                perm[static_cast<size_t>((i + 1) % num_nodes)];
        }

        int64_t* xb = out_x + b * seq_x_len;
        int64_t* yb = out_y + b * seq_x_len;
        for (int64_t k = 0; k < seq_x_len; ++k) yb[k] = -100;

        int64_t pos = 0;
        for (int64_t idx = 0; idx < num_nodes; ++idx) {
            int64_t u = order[static_cast<size_t>(idx)];
            int64_t v = nxt[static_cast<size_t>(u)];
            xb[pos] = vocab_offset + u;
            xb[pos + 1] = arrow_token;
            xb[pos + 2] = vocab_offset + v;
            xb[pos + 3] = sep_token;
            pos += 4;
        }

        int64_t start = static_cast<int64_t>(rng.bounded(static_cast<uint64_t>(num_nodes)));
        int64_t cur = start;
        for (int64_t h = 0; h < hops; ++h) cur = nxt[static_cast<size_t>(cur)];

        xb[pos] = query_token;
        xb[pos + 1] = vocab_offset + start;
        xb[pos + 2] = answer_token;
        yb[pos + 2] = vocab_offset + cur;
    }
}

// ---------------------------------------------------------------------------
// 3. OpenMP Paired Moving-Block Bootstrap (Statistical Significance Engine)
// ---------------------------------------------------------------------------
// Computes bootstrap distribution of mean(loss_b - loss_a) over contiguous blocks
// to produce exact 95% CI and one-sided p-value (P(mean_delta >= 0)).
BI_EXPORT void paired_block_bootstrap_cpp(
    const double* diffs,   // [n_samples] = loss_candidate - loss_baseline (negative = better)
    int64_t n_samples,
    int64_t block_len,
    int64_t n_replicates,
    uint64_t seed,
    double* out_means      // [n_replicates]
) {
    if (n_samples <= 0 || n_replicates <= 0) return;
    if (block_len <= 0) block_len = 1;
    if (block_len > n_samples) block_len = n_samples;

    // Precompute prefix sums for O(1) block sum lookup!
    std::vector<double> prefix(static_cast<size_t>(n_samples + 1), 0.0);
    for (int64_t i = 0; i < n_samples; ++i) {
        prefix[static_cast<size_t>(i + 1)] = prefix[static_cast<size_t>(i)] + diffs[i];
    }

    const int64_t max_start = n_samples - block_len + 1;
    const int64_t n_blocks = (n_samples + block_len - 1) / block_len;

#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < n_replicates; ++r) {
        Xoshiro256PP rng(seed + static_cast<uint64_t>(r) * 0x517cc1b727220a95ULL + 7ULL);
        double total = 0.0;
        int64_t count = 0;
        for (int64_t blk = 0; blk < n_blocks; ++blk) {
            int64_t st = static_cast<int64_t>(rng.bounded(static_cast<uint64_t>(max_start)));
            int64_t take = std::min(block_len, n_samples - count);
            total += prefix[static_cast<size_t>(st + take)] - prefix[static_cast<size_t>(st)];
            count += take;
        }
        out_means[r] = total / static_cast<double>(count);
    }
}

// ---------------------------------------------------------------------------
// 4. OpenMP Fast uint16 Shard Auditor (Bounds, EOT Document Count, Entropy)
// ---------------------------------------------------------------------------
BI_EXPORT void audit_shard_tokens_cpp(
    const uint16_t* tokens,
    int64_t n_tokens,
    int64_t vocab_size,
    uint16_t eot_token,
    int64_t* out_max_token,
    int64_t* out_oob_count,
    int64_t* out_doc_count,
    double* out_entropy_nats
) {
    int64_t max_tok = 0;
    int64_t oob = 0;
    int64_t docs = 0;

    std::vector<uint64_t> hist(65536, 0ULL);

#pragma omp parallel
    {
        int64_t l_max = 0;
        int64_t l_oob = 0;
        int64_t l_docs = 0;
        std::vector<uint64_t> l_hist(65536, 0ULL);

#pragma omp for schedule(static)
        for (int64_t i = 0; i < n_tokens; ++i) {
            uint16_t t = tokens[i];
            if (static_cast<int64_t>(t) > l_max) l_max = t;
            if (static_cast<int64_t>(t) >= vocab_size) ++l_oob;
            if (t == eot_token) ++l_docs;
            ++l_hist[t];
        }

#pragma omp critical
        {
            if (l_max > max_tok) max_tok = l_max;
            oob += l_oob;
            docs += l_docs;
            for (size_t k = 0; k < 65536; ++k) hist[k] += l_hist[k];
        }
    }

    double entropy = 0.0;
    if (n_tokens > 0) {
        const double inv_n = 1.0 / static_cast<double>(n_tokens);
        for (size_t k = 0; k < 65536; ++k) {
            if (hist[k] > 0) {
                double p = static_cast<double>(hist[k]) * inv_n;
                entropy -= p * std::log(p);
            }
        }
    }

    *out_max_token = max_tok;
    *out_oob_count = oob;
    *out_doc_count = docs;
    *out_entropy_nats = entropy;
}
