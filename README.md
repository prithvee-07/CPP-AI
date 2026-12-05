# moe-runner

[![CI](https://github.com/prithvee-07/CPP-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/prithvee-07/CPP-AI/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg?logo=cplusplus)](https://en.cppreference.com/w/cpp/20)
[![CMake](https://img.shields.io/badge/CMake-3.20%2B-064F8C.svg?logo=cmake)](https://cmake.org)

A from-scratch C++ inference engine for **frontier-size Mixture-of-Experts
models**, built for fast local inference on CPU + a single consumer GPU.

The capability of a 2026 open model lives in its *total* parameters (hundreds
of billions to trillions); the *speed* lives in its *active* parameters per
token (3–50B). This engine is designed around that split: keep the whole model
in cheap CPU RAM, keep the hot path on the GPU, and move only what each token
needs.

## Why MoE (not dense 405B)

A dense 405B model reads ~all weights per token — on CPU that's memory-bandwidth
bound to roughly 1 tok/s even on a big server. An MoE model with ~13B active
reads ~15× less per token for comparable quality. Every frontier open release in
2026 is a sparse MoE for exactly this reason.

Target models: Qwen3.5-122B-A10B, DeepSeek-V4-Flash (284B/13B), scaling up to
DeepSeek-V4-Pro (1.6T/49B) on a big-RAM box.

## Architecture

```
                 GPU (VRAM, high bandwidth)        CPU (DRAM, big + cheap)
  per token →  [ attention + KV-cache ]           [ all routed experts ]
               [ shared experts, head ]                   │
               [ router: pick top-k ]  ──activation──►  compute (cold)
                        ▲                                  │
          hot experts ──┘                                 │
          (VRAM cache) ◄──────────── result ◄─────────────┘
```

- **Attention, KV-cache, shared experts, embeddings/head** → GPU VRAM.
- **Routed experts** → CPU RAM; the token's small activation crosses PCIe,
  not the multi-MB expert.
- **Hot-expert cache** in spare VRAM, managed by the scheduler — the main
  speed lever after quantization.

## Build & run

```bash
cmake -B build
cmake --build build -j
./build/moe_sched_sim 2000      # simulate 2000 decode tokens
ctest --test-dir build          # run the unit + integration tests
```

`moe_sched_sim` exercises the expert scheduler against skewed routing and
reports cache hit-rate — tune the policy before any kernel exists.

The CPU backend parallelizes `matvec` over output rows with OpenMP when it is
available (respects `OMP_NUM_THREADS`); the split is bit-for-bit identical to
the serial result. Without OpenMP it builds and runs single-threaded.

## Run a model & verify M1 (the oracle)

> **Status: M1 verified against llama.cpp.** On two `stories` llama GGUFs
> (F32 and Q8_0) × four token sequences each, the reference forward pass
> token-matches `llama-cpp-python` on **8/8** cases. F32 is near-exact
> (cosine ≈ 1.0, max \|err\| ≤ 6e-3); the Q8_0 path matches tokens with
> larger numeric error (cosine ≥ 0.9987) — tightening the quant path is the
> next step. Reproduce with the recipe below.

```bash
# token ids in, logits out (no tokenizer — this is a pure engine/reference tool)
./build/moe_run model.gguf --tokens 1,2,3 --topk 10
./build/moe_run model.gguf --tokens 1,2,3 --dump ours.f32   # last-token logits, raw f32
./build/moe_run model.gguf --tokens 1,2,3 --ref ref.f32     # diff vs a reference dump
```

`--ref` prints max/mean/RMS error, cosine similarity and whether the argmax
(greedy next token) agrees, and exits non-zero on an argmax mismatch — so it
drops straight into CI. The M1 rule is *token-match a known-good impl*, so the
reference dump should come from one. Using llama-cpp-python on the **same token
ids**:

```python
import numpy as np
from llama_cpp import Llama
m = Llama("model.gguf", logits_all=True, n_ctx=512, verbose=False)
ids = [1, 2, 3]                       # feed moe_run the identical --tokens
m.eval(ids)
np.asarray(m.eval_logits[-1], dtype=np.float32).tofile("ref.f32")
```

A matching argmax with small numeric error (f16 vs f32, op ordering) is the
pass; a large error or differing argmax usually means a model-specific
convention (router gating, or the RoPE pairing) needs adjusting for that
architecture.

RoPE pairing (`norm` = consecutive pairs, used by the llama family; `neox` =
rotate-halves, used by Qwen/DeepSeek) is chosen automatically from the GGUF
`general.architecture`, mirroring llama.cpp's `llama_model_rope_type`. The
mapping is conservative — confirmed-`norm` architectures are listed in
`src/rope.cpp` and everything else defaults to `neox`. Override it for a given
run with `--rope norm|neox|none` (e.g. to verify a new architecture before
adding it to the table):

```bash
./build/moe_run model.gguf --tokens 1,2,3 --rope neox   # force rotate-halves
```

## Roadmap (correctness → speed)

| M | Goal | Deliverable |
|---|------|-------------|
| M1 | Correct, slow, CPU, F32 | reference forward pass; token-match a known-good impl |
| M2 | Quantization | Q4/Q8 GGUF load + dequant matmul |
| M3 | CPU speed | AVX-512/AMX kernels, threads, KV-cache |
| M4 | GPU hybrid | CUDA backend; experts in RAM, activation over PCIe |
| M5 | Scheduler | hot-expert VRAM cache, CPU-vs-stream cost model, prefetch |

**Rule:** M1 before everything. A correct reference forward pass is the oracle
every later optimization is tested against.

## Layout

```
include/moe/
  tensor.hpp     typed non-owning views over mmapped weights + quant geometry
  model.hpp      hyperparameters + weight container
  loader.hpp     GGUF loader interface (implement mmap + header parse)
  backend.hpp    compute backend interface (CPU now, CUDA at M4)
  kv_cache.hpp   per-sequence K/V cache
  moe_layer.hpp  router + ExpertScheduler (the core contribution)
src/
  tensor.cpp     dtype/block geometry
  scheduler.cpp  LRU hot-cache + cost-model placement (M5 seed)
  main.cpp       scheduler simulation harness
```

## Next implementation steps

1. `load_gguf()` in a new `src/loader.cpp` — mmap, parse header, populate
   `Model`. Start by just reading metadata and tensor names.
2. A `CpuBackendF32` implementing `backend.hpp` with naive matvec — enough for
   M1 correctness on a small model.
3. The forward pass: embed → N× (RMSNorm, attention w/ RoPE + KV, MoE FFN) →
   norm → logits. Wire the scheduler into the MoE FFN step.

## License

MIT — see [LICENSE](LICENSE).

The GGUF container and the quant block layouts / dequantizers in `dequant.cpp`
follow the reference implementations in [ggml](https://github.com/ggml-org/ggml)
(also MIT), so ggml-produced files load bit-for-bit. ggml's copyright and
permission notice are reproduced in [NOTICE](NOTICE) as that license requires.
