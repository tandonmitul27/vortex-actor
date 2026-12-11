// actor-level imbalance (max/mean) of the skew-study inputs, from the same generators the apps use
#include "../../tests/regression/fgc_common/fgc_skew.h"
#include <cstring>
#include <iostream>
using namespace fgc;
static double mx(const std::vector<double>& v) { double m = 0, s = 0; for (double x : v) { m = std::max(m, x); s += x; } return m / (s / v.size()); }
int main(int argc, char** argv) {
    uint32_t N = atoi(argv[1]);
    std::string kind = argv[2];
    if (kind == "graph" || kind == "dgraph") {  // N R nz a:b:c
        uint32_t R = atoi(argv[3]); double nz = atof(argv[4]); Rmat rm = parse_rmat(argv[5]);
        bool dir = kind == "dgraph";
        Csr g = graph_input(N, R, nz, 12345, rm, dir);
        std::vector<double> out(N, 0), in(N, 0); uint32_t n = g.num_rows(), maxdeg = 0, iso = 0;
        for (uint32_t r = 0; r < n; ++r) { uint32_t s = g.storage(r), d = g.offsets[s + 1] - g.offsets[s]; out[r % N] += d; maxdeg = std::max(maxdeg, d); iso += d == 0;
            for (uint32_t k = g.offsets[s]; k < g.offsets[s + 1]; ++k) in[g.cols[k] % N] += 1; }
        printf("N=%u %s R=%u a=%s nnz=%zu maxdeg=%u isolated=%.1f%% send max/mean %.2f recv max/mean %.2f\n", N, kind.c_str(), R, argv[5], g.cols.size(), maxdeg, 100.0 * iso / n, mx(out), mx(in));
    } else if (kind == "keys") {  // N M L alpha
        uint32_t M = atoi(argv[3]), L = atoi(argv[4]); double al = atof(argv[5]);
        auto k = zipf_keys(N, M, N * L, al, 777); std::vector<double> in(N, 0); for (auto x : k) in[x / L] += 1;
        printf("N=%u keys alpha=%.2f recv max/mean %.2f\n", N, al, mx(in));
    } else {  // darts: N R alpha
        auto c = zipf_counts(N, atoi(argv[3]), atof(argv[4]), 777); std::vector<double> v(c.begin(), c.end());
        printf("N=%u darts alpha=%.2f send max/mean %.2f\n", N, atof(argv[4]), mx(v));
    }
}
