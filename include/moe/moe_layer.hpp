// moe/moe_layer.hpp — router + the expert scheduler (the core of the project).
//
// This is where a from-scratch engine earns its speed. For each token the
// router picks top-k experts; the scheduler decides WHERE each one runs:
//   - GPU_CACHE : weights already resident in the VRAM hot-cache (cheapest)
//   - GPU_STREAM: copy weights CPU->GPU over PCIe, compute on GPU, maybe cache
//   - CPU_COMPUTE: leave weights in RAM, compute on CPU, ship activation back
//
// The decision is a runtime cost-model comparison (transfer vs CPU compute),
// adapted from measured timings — the idea Apex/KTransformers build on.
#pragma once
#include <cstdint>
#include <list>
#include <unordered_map>
#include <vector>

namespace moe {

enum class ExecPlace : uint8_t { GPU_CACHE, GPU_STREAM, CPU_COMPUTE };

// Global identity of one expert = (layer, index-within-layer).
struct ExpertId {
    int32_t layer;
    int32_t idx;
    uint64_t key() const { return (uint64_t(uint32_t(layer)) << 32) | uint32_t(idx); }
    bool operator==(const ExpertId& o) const { return layer == o.layer && idx == o.idx; }
};

struct SchedConfig {
    std::size_t vram_budget_bytes = 0;  // VRAM set aside for the expert cache
    std::size_t expert_bytes      = 0;  // size of one (quantized) expert
    // Cost model inputs (nanoseconds), refined from measurements at runtime.
    double pcie_bytes_per_ns      = 24.0;   // ~24 GB/s effective PCIe copy
    double cpu_expert_compute_ns  = 120000; // time to run one expert on CPU
    double gpu_expert_compute_ns  = 8000;   // time to run one expert on GPU
    bool   gpu_available          = false;
};

struct SchedStats {
    uint64_t decisions = 0, cache_hits = 0, streams = 0, cpu_runs = 0, evictions = 0;
    double hit_rate() const { return decisions ? double(cache_hits) / decisions : 0.0; }
};

// One decision for one selected expert in the current token.
struct ExpertPlan { ExpertId id; ExecPlace place; };

class ExpertScheduler {
public:
    explicit ExpertScheduler(SchedConfig c);

    // Given the experts the router selected for a token, return a plan per
    // expert and update the hot-cache (LRU). Call once per MoE layer per token.
    std::vector<ExpertPlan> plan(const std::vector<ExpertId>& selected);

    // Feed back a measured expert time so the cost model tracks reality.
    void observe_cpu_ns(double ns);
    void observe_gpu_ns(double ns);

    const SchedStats& stats() const { return stats_; }
    std::size_t cache_slots() const { return capacity_; }
    std::size_t cache_resident() const { return lru_.size(); }

    // How many future reuses are needed before streaming+caching an expert
    // beats recomputing it on the CPU every time. Derived from the cost model.
    uint32_t admit_threshold() const;

private:
    bool cached(uint64_t k) const { return pos_.count(k) != 0; }
    void touch(uint64_t k);                 // move to MRU
    void insert(uint64_t k);                // insert, evicting LRU if full
    bool admit_over_victim(uint64_t k) const;  // TinyLFU-style admission guard

    SchedConfig cfg_;
    std::size_t capacity_ = 0;              // expert slots that fit in VRAM budget
    std::list<uint64_t> lru_;               // front = MRU, back = LRU
    std::unordered_map<uint64_t, std::list<uint64_t>::iterator> pos_;
    std::unordered_map<uint64_t, uint32_t> freq_;  // lifetime access count per expert
    SchedStats stats_;
};

}  // namespace moe
