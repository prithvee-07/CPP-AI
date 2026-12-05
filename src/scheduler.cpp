// src/scheduler.cpp — expert scheduler implementation (M5 seed).
//
// A real, if simple, LRU hot-cache plus a cost-model placement decision.
// Everything here is CPU-side bookkeeping; no kernels required, so you can
// develop and test the policy long before the GPU path exists.
#include "moe/moe_layer.hpp"
#include <algorithm>

namespace moe {

ExpertScheduler::ExpertScheduler(SchedConfig c) : cfg_(c) {
    if (cfg_.gpu_available && cfg_.expert_bytes > 0)
        capacity_ = cfg_.vram_budget_bytes / cfg_.expert_bytes;
    // capacity_ == 0  => pure CPU mode (no hot-cache), which is a valid M1-M3 state.
}

void ExpertScheduler::touch(uint64_t k) {
    auto it = pos_.find(k);
    if (it != pos_.end()) lru_.splice(lru_.begin(), lru_, it->second);
}

void ExpertScheduler::insert(uint64_t k) {
    if (capacity_ == 0) return;
    if (lru_.size() >= capacity_) {
        uint64_t victim = lru_.back();
        lru_.pop_back();
        pos_.erase(victim);
        ++stats_.evictions;
    }
    lru_.push_front(k);
    pos_[k] = lru_.begin();
}

// Admission guard (TinyLFU-style): with a full cache, only evict the LRU
// resident if the candidate has actually been used more than it. This stops a
// steady trickle of cold, barely-reused experts from evicting the hot set and
// thrashing the cache — the central failure mode of a too-small expert cache.
bool ExpertScheduler::admit_over_victim(uint64_t k) const {
    if (lru_.size() < capacity_) return true;   // room to spare
    const uint64_t victim = lru_.back();
    auto vf = freq_.find(victim);
    auto kf = freq_.find(k);
    const uint32_t victim_freq = vf == freq_.end() ? 0 : vf->second;
    const uint32_t cand_freq   = kf == freq_.end() ? 0 : kf->second;
    return cand_freq > victim_freq;
}

// Caching an expert pays a one-time PCIe copy, then every future hit costs a
// cheap GPU run instead of an expensive CPU run. So the copy is worth it once
// the expert is reused enough:
//
//   copy_ns  <  future_hits * (cpu_compute_ns - gpu_compute_ns)
//
// This returns the break-even future_hits, i.e. how popular an expert must be
// before we admit it to the VRAM cache. Skewed MoE routing means the top
// experts clear this bar almost immediately.
uint32_t ExpertScheduler::admit_threshold() const {
    if (!cfg_.gpu_available || capacity_ == 0) return UINT32_MAX;  // never cache
    const double copy_ns = double(cfg_.expert_bytes) / cfg_.pcie_bytes_per_ns;
    const double saved_per_hit = cfg_.cpu_expert_compute_ns - cfg_.gpu_expert_compute_ns;
    if (saved_per_hit <= 0) return UINT32_MAX;  // GPU not actually cheaper
    return static_cast<uint32_t>(copy_ns / saved_per_hit) + 1;
}

std::vector<ExpertPlan> ExpertScheduler::plan(const std::vector<ExpertId>& selected) {
    std::vector<ExpertPlan> out;
    out.reserve(selected.size());
    const uint32_t admit = admit_threshold();
    for (const auto& e : selected) {
        const uint64_t k = e.key();
        ++stats_.decisions;
        const uint32_t seen = ++freq_[k];   // this selection counts
        ExecPlace place;
        if (cached(k)) {
            touch(k);
            place = ExecPlace::GPU_CACHE;
            ++stats_.cache_hits;
        } else if (seen >= admit && admit_over_victim(k)) {
            insert(k);               // hot enough to earn a slot: cache it
            place = ExecPlace::GPU_STREAM;
            ++stats_.streams;
        } else {
            place = ExecPlace::CPU_COMPUTE;   // compute in place this time
            ++stats_.cpu_runs;
        }
        out.push_back({e, place});
    }
    return out;
}

// Exponential moving averages keep the cost model tracking real hardware.
void ExpertScheduler::observe_cpu_ns(double ns) {
    cfg_.cpu_expert_compute_ns = 0.9 * cfg_.cpu_expert_compute_ns + 0.1 * ns;
}
void ExpertScheduler::observe_gpu_ns(double ns) {
    cfg_.gpu_expert_compute_ns = 0.9 * cfg_.gpu_expert_compute_ns + 0.1 * ns;
}

}  // namespace moe
