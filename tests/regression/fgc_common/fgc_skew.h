#ifndef _FGC_SKEW_H_
#define _FGC_SKEW_H_

// Skewed inputs for the skew study (host only). Every generator keeps the
// data structure and the expected amount of work of the uniform input it
// replaces; only how the work is spread over keys, vertices or actors changes.
// Hot keys and vertices are placed on random labels (fixed seed), so they
// land on random actors, identically for every design.
//   R-MAT (Chakrabarti et al.; Graph500 uses a=.57 b=c=.19): option -g a:b:c
//   Zipf keys / dart counts: option -a alpha

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <unordered_set>
#include <vector>
#include "fgc_graph.h"

namespace fgc {

struct Rmat {
    double a = 0, b = 0, c = 0;
    bool on() const { return a > 0; }
};

inline Rmat parse_rmat(const char* s) {
    Rmat r;
    if (std::sscanf(s, "%lf:%lf:%lf", &r.a, &r.b, &r.c) != 3 || r.a + r.b + r.c >= 1.0) {
        std::fprintf(stderr, "bad -g %s (want a:b:c, a+b+c < 1)\n", s);
        std::exit(1);
    }
    return r;
}

// a random relabelling of n ids
inline std::vector<uint32_t> random_labels(uint32_t n, uint64_t seed) {
    std::vector<uint32_t> p(n);
    std::iota(p.begin(), p.end(), 0u);
    std::mt19937_64 rng(seed);
    std::shuffle(p.begin(), p.end(), rng);
    return p;
}

// `count` distinct R-MAT pairs (u, v), u != v, both < n, already relabelled;
// undirected pairs are stored once with u < v.
inline std::vector<std::pair<uint32_t, uint32_t>> rmat_pairs(uint32_t n, uint64_t count, const Rmat& rm,
                                                            bool undirected, uint64_t seed) {
    uint32_t scale = 0;
    while ((1ull << scale) < n) ++scale;
    const auto lab = random_labels(n, seed ^ 0x5eedull);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::unordered_set<uint64_t> seen;
    seen.reserve(count * 2);
    std::vector<std::pair<uint32_t, uint32_t>> out;
    out.reserve(count);
    const uint64_t cap = count * 1000 + 1000;
    for (uint64_t tries = 0; out.size() < count; ++tries) {
        if (tries > cap) {
            std::fprintf(stderr, "rmat: only %zu of %llu distinct pairs\n", out.size(), (unsigned long long)count);
            std::exit(1);
        }
        uint32_t x = 0, y = 0;
        for (uint32_t l = 0; l < scale; ++l) {
            double r = u01(rng);
            uint32_t bx = 0, by = 0;
            if (r < rm.a) {
            } else if (r < rm.a + rm.b) {
                by = 1;
            } else if (r < rm.a + rm.b + rm.c) {
                bx = 1;
            } else {
                bx = 1; by = 1;
            }
            x = (x << 1) | bx;
            y = (y << 1) | by;
        }
        if (x >= n || y >= n || x == y) continue;
        uint32_t s = lab[x], t = lab[y];
        if (undirected && s > t) std::swap(s, t);
        if (!seen.insert(((uint64_t)s << 32) | t).second) continue;
        out.emplace_back(s, t);
    }
    return out;
}

inline Csr csr_from_adj(uint32_t num_actors, uint32_t rows_per_actor, std::vector<std::vector<uint32_t>>& adj) {
    Csr g{num_actors, rows_per_actor, {}, {}};
    const uint32_t n = g.num_rows();
    g.offsets.assign((size_t)n + 1, 0);
    for (uint32_t r = 0; r < n; ++r) {
        std::sort(adj[r].begin(), adj[r].end());
        g.offsets[g.storage(r) + 1] = (uint32_t)adj[r].size();
    }
    for (uint32_t s = 0; s < n; ++s) g.offsets[s + 1] += g.offsets[s];
    g.cols.resize(g.offsets[n]);
    for (uint32_t r = 0; r < n; ++r) {
        std::copy(adj[r].begin(), adj[r].end(), g.cols.begin() + g.offsets[g.storage(r)]);
    }
    return g;
}

// The expected number of nonzeros of the Erdos-Renyi input it replaces
// (same p as fgc_graph.h): undirected pairs, or directed entries.
inline uint64_t er_count(uint32_t n, double nz_per_row, bool undirected) {
    double p = n > 1 ? (2.0 * (nz_per_row - 1)) / n : 0.0;
    if (p > 1.0) p = 1.0;
    double pairs = undirected ? (double)n * (n - 1) / 2.0 : (double)n * (n - 1);
    return (uint64_t)std::llround(p * pairs);
}

// Erdos-Renyi as before, or R-MAT with the same expected nonzeros.
inline Csr graph_input(uint32_t N, uint32_t R, double nz_per_row, uint64_t seed, const Rmat& rm, bool directed) {
    if (!rm.on()) return directed ? erdos_renyi_directed(N, R, nz_per_row, seed) : erdos_renyi(N, R, nz_per_row, seed);
    const uint32_t n = N * R;
    auto pairs = rmat_pairs(n, er_count(n, nz_per_row, !directed), rm, !directed, seed);
    std::vector<std::vector<uint32_t>> adj(n);
    for (auto& e : pairs) {
        adj[e.first].push_back(e.second);
        if (!directed) adj[e.second].push_back(e.first);
    }
    return csr_from_adj(N, R, adj);
}

// Zipf(alpha) over `range` keys: rank k has weight (k + 1)^-alpha, ranks on
// random keys. Draw i of actor a is keys[a * M + i].
inline std::vector<uint32_t> zipf_keys(uint32_t N, uint32_t M, uint32_t range, double alpha, uint64_t seed) {
    std::vector<double> cdf(range);
    double s = 0.0;
    for (uint32_t k = 0; k < range; ++k) cdf[k] = (s += std::pow((double)(k + 1), -alpha));
    for (auto& v : cdf) v /= s;
    const auto lab = random_labels(range, seed ^ 0x5eedull);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<uint32_t> keys((uint64_t)N * M);
    for (auto& k : keys) {
        uint32_t r = (uint32_t)(std::lower_bound(cdf.begin(), cdf.end(), u01(rng)) - cdf.begin());
        k = lab[std::min(r, range - 1)];
    }
    return keys;
}

// N counts summing to N * mean, proportional to Zipf(alpha) weights on random
// actors, each at least 1.
inline std::vector<uint32_t> zipf_counts(uint32_t N, uint32_t mean, double alpha, uint64_t seed) {
    const auto lab = random_labels(N, seed ^ 0x5eedull);
    std::vector<double> w(N);
    double s = 0.0;
    for (uint32_t k = 0; k < N; ++k) s += (w[k] = std::pow((double)(k + 1), -alpha));
    const uint64_t total = (uint64_t)N * mean;
    std::vector<uint32_t> c(N);
    uint64_t sum = 0;
    for (uint32_t k = 0; k < N; ++k) {
        c[lab[k]] = std::max<uint32_t>(1, (uint32_t)std::floor(total * w[k] / s));
        sum += c[lab[k]];
    }
    // put the rounding difference on the hottest actor
    c[lab[0]] = (uint32_t)((int64_t)c[lab[0]] + (int64_t)total - (int64_t)sum);
    return c;
}

// Bale's toposort input with R-MAT entries: upper triangular with a full
// diagonal, the same expected nz entries per row above it, then rows and
// columns randomly permuted as in Bale. The pairs are relabelled before they
// are put in the triangle, so a hub's row and column lengths are random.
inline std::vector<std::vector<uint32_t>> toposort_rmat(uint32_t n, double nz, uint64_t seed, const Rmat& rm) {
    double p = n > 1 ? 2.0 * nz / (n - 1) : 0.0;
    if (p > 1.0) p = 1.0;
    auto pairs = rmat_pairs(n, (uint64_t)std::llround(p * (double)n * (n - 1) / 2.0), rm, true, seed);
    std::sort(pairs.begin(), pairs.end());
    std::mt19937_64 rng(seed);
    std::vector<uint32_t> rp(n), cp(n);
    std::iota(rp.begin(), rp.end(), 0u);
    std::iota(cp.begin(), cp.end(), 0u);
    std::shuffle(rp.begin(), rp.end(), rng);
    std::shuffle(cp.begin(), cp.end(), rng);
    std::vector<std::vector<uint32_t>> m(n);
    for (uint32_t i = 0; i < n; ++i) m[rp[i]].push_back(cp[i]);
    for (auto& e : pairs) m[rp[e.first]].push_back(cp[e.second]);
    return m;
}

// BFS root on an R-MAT graph: the smallest vertex of the largest connected
// component (labels are random, so it is a random vertex of that component).
inline uint32_t bfs_root(const Csr& g) {
    const uint32_t n = g.num_rows();
    std::vector<uint32_t> comp(n, UINT32_MAX), size;
    for (uint32_t s = 0; s < n; ++s) {
        if (comp[s] != UINT32_MAX) continue;
        uint32_t c = (uint32_t)size.size(), cnt = 0;
        std::vector<uint32_t> st{s};
        comp[s] = c;
        while (!st.empty()) {
            uint32_t v = st.back(); st.pop_back(); ++cnt;
            uint32_t sv = g.storage(v);
            for (uint32_t k = g.offsets[sv]; k < g.offsets[sv + 1]; ++k) {
                uint32_t w = g.cols[k];
                if (comp[w] == UINT32_MAX) { comp[w] = c; st.push_back(w); }
            }
        }
        size.push_back(cnt);
    }
    uint32_t best = (uint32_t)(std::max_element(size.begin(), size.end()) - size.begin());
    for (uint32_t v = 0; v < n; ++v) if (comp[v] == best) return v;
    return 0;
}

} // namespace fgc

#endif
