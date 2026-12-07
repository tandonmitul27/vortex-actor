// X5: per-actor PageRank work from the real generator (fgc_graph.h, seed 12345), and the
// done() spread it predicts: a warp finishes a round with its most loaded lane.
#include <cstdio>
#include <cstdint>
#include <vector>
#include <algorithm>
#include "fgc_graph.h"
int main() {
    struct M { const char* name; uint32_t N, T; } ms[] = {{"1x4x4", 16, 4}, {"1x4x16", 64, 16}, {"4x4x16", 256, 16}};
    for (auto& m : ms)
        for (uint32_t l : {4u, 16u, 64u}) {
            const fgc::Csr g = fgc::erdos_renyi(m.N, l, 8, 12345);
            std::vector<double> a(m.N, 0);
            for (uint32_t r = 0; r < g.num_rows(); ++r) {
                uint32_t s = g.storage(r);
                a[r % m.N] += g.offsets[s + 1] - g.offsets[s];
            }
            double mean = 0; for (double x : a) mean += x; mean /= m.N;
            std::vector<double> w;
            for (uint32_t i = 0; i < m.N; i += m.T) w.push_back(*std::max_element(a.begin() + i, a.begin() + i + m.T));
            double amax = *std::max_element(a.begin(), a.end()), amin = *std::min_element(a.begin(), a.end());
            double wmax = *std::max_element(w.begin(), w.end()), wmin = *std::min_element(w.begin(), w.end());
            printf("%s l%-3u edges/actor %.0f  actor max/mean %.3f min/mean %.3f  warp-max spread %.1f%%\n",
                   m.name, l, mean, amax / mean, amin / mean, 100 * (wmax - wmin) / mean);
        }
}
