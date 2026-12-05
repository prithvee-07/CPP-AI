// src/main.cpp — harness that exercises the scheduler before any kernels exist.
//
// Simulates MoE routing for a decode run: each token, each layer picks top-k
// experts from a skewed (Zipf-ish) popularity distribution — real routers are
// far from uniform, which is exactly why a hot-cache works. Prints cache
// hit-rate and the CPU/stream/cache split so you can tune the policy today.
#include "moe/moe_layer.hpp"
#include <cstdio>
#include <random>
#include <vector>

using namespace moe;

int main(int argc, char** argv) {
    // --- toy model dimensions (stand in for, e.g., a 256-expert / top-8 layer)
    const int   n_layers   = 32;
    const int   n_experts  = 256;
    const int   top_k      = 8;
    const int   tokens     = argc > 1 ? std::atoi(argv[1]) : 512;

    SchedConfig sc;
    sc.gpu_available     = true;
    sc.expert_bytes      = 9ull * 1024 * 1024;   // ~9 MiB per Q4 expert
    sc.vram_budget_bytes = 4ull * 1024 * 1024 * 1024;  // 4 GiB VRAM for cache
    ExpertScheduler sched(sc);

    std::mt19937 rng(42);
    // Skewed popularity: expert i chosen with weight ~ 1/(i+1) per layer.
    std::vector<std::discrete_distribution<int>> dist(n_layers);
    for (int l = 0; l < n_layers; ++l) {
        std::vector<double> w(n_experts);
        for (int i = 0; i < n_experts; ++i) w[i] = 1.0 / (i + 1);
        dist[l] = std::discrete_distribution<int>(w.begin(), w.end());
    }

    for (int t = 0; t < tokens; ++t) {
        for (int l = 0; l < n_layers; ++l) {
            std::vector<ExpertId> sel;
            sel.reserve(top_k);
            // pick top_k distinct experts for this (token, layer)
            while ((int)sel.size() < top_k) {
                int idx = dist[l](rng);
                bool dup = false;
                for (auto& s : sel) if (s.idx == idx) { dup = true; break; }
                if (!dup) sel.push_back({l, idx});
            }
            sched.plan(sel);
        }
    }

    const auto& s = sched.stats();
    std::printf("cache slots      : %zu experts (%.1f GiB budget)\n",
                sched.cache_slots(), sc.vram_budget_bytes / 1073741824.0);
    std::printf("admit threshold  : %u reuses to break even on the PCIe copy\n",
                sched.admit_threshold());
    std::printf("decisions        : %llu\n", (unsigned long long)s.decisions);
    std::printf("  GPU cache hits : %llu (%.1f%%)\n",
                (unsigned long long)s.cache_hits, 100.0 * s.hit_rate());
    std::printf("  GPU streams    : %llu\n", (unsigned long long)s.streams);
    std::printf("  CPU computes   : %llu\n", (unsigned long long)s.cpu_runs);
    std::printf("  evictions      : %llu\n", (unsigned long long)s.evictions);
    std::printf("resident now     : %zu / %zu slots\n",
                sched.cache_resident(), sched.cache_slots());
    return 0;
}
