# Session Handoff — moe-runner

**Saved:** 2026-12-05
**Surface:** Claude Code (CLI, bash + filesystem + `gh`)
**Repo:** https://github.com/prithvee-07/CPP-AI — branch `main`, HEAD `c92b5b7`
**Session summary:** Made RoPE pairing per-architecture (Norm vs NeoX), CI green,
then **closed the M1 oracle loop against llama.cpp**: the reference forward pass
token-matches llama-cpp-python (8/8 argmax across two models × four token
sequences). F32 is near-exact (cosine ~1.0); the Q8_0 quant path matches tokens
but carries larger numeric error — the next thing to tighten.

> Written for: the next coding agent/developer continuing this project with a
> different tool. Treat the repo as the source of truth; this file is the map.

---

## Project Context

`moe-runner` is a **from-scratch C++20 Mixture-of-Experts inference engine**,
correctness-first. The guiding rule is **M1 before everything**: build a slow,
CPU, F32 reference forward pass whose output **token-matches a known-good
implementation** (llama.cpp), then use that as the oracle for every later
optimization (quant kernels, SIMD, GPU, the expert scheduler).

Target models: Qwen3.5 / DeepSeek-V4 family GGUF files. It is ggml/GGUF
compatible by design. Security posture matters: **model files are untrusted
input** — every read in the loader is bounds-checked, arithmetic is
overflow-checked, failures throw `std::runtime_error` (fail-closed), and the
loader is fuzzed in CI.

Roadmap (see README): M1 correctness → M2 quant → M3 CPU speed → M4 GPU hybrid
→ M5 expert scheduler. **Do not jump ahead of M1.**

> Note: the repo's `AGENTS.md` describes a *different* project (a "security-first
> SAST scanner") and does **not** match this codebase. Follow the README/ROADMAP
> and this handoff for moe-runner; treat `AGENTS.md` as stale/unrelated unless
> the user says otherwise.

## Environment

- **Build:** CMake ≥3.20, C++20. `cmake -B build && cmake --build build -j`.
  Flags: `-Wall -Wextra -O3 -march=native`. OpenMP is optional (auto-detected).
- **Tests:** `cmake -B build -DMOE_BUILD_TESTS=ON` then `ctest --test-dir build`.
  8 suites, all assert-based. Tests force `-UNDEBUG` so asserts stay live even
  in Release (otherwise NDEBUG strips them and tests pass vacuously).
- **CI** (`.github/workflows/ci.yml`): gcc+clang × Debug+Release with `-Werror`,
  a libFuzzer loader job (60 s), and ASan+UBSan over the whole suite. CodeQL in
  a separate workflow. Actions are SHA-pinned; Dependabot watches them.
  **If you add a new `src/*.cpp` that the loader path needs, also add it to the
  fuzz job's explicit compile list** — that job compiles a source subset, not
  the CMake target. (This bit us this session.)
- **git identity is intentionally** `prithvee-07 <prithvee-07@users.noreply.github.com>`
  for privacy — do not change it or expose the user's real email anywhere.
- **Commit attribution required:** end commit messages with
  `Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>` (adapt to your own
  tool's attribution). PR descriptions end with the Claude Code generated-with line.

## Code Map (what lives where)

- `include/moe/tensor.hpp` + `src/tensor.cpp` — `DType` (F32/F16/Q8_0/Q4_0 + all
  k-quants), `Tensor` (non-owning view over mmap), `block_geom()`.
  Shape convention: `Tensor.shape` is row-major `{out, in}` = **reverse** of the
  ggml ne-order (ne[0]=in is contiguous).
- `include/moe/model.hpp` — `ModelConfig` (+ `rope_type`) and `Model` (tensor map).
- `src/loader.cpp` — hardened GGUF v2/v3 parser (mmap, bounds-checked LE reads,
  no struct casts, little-endian `static_assert`). Fills `ModelConfig` from
  `{arch}.`-prefixed metadata; infers vocab from `token_embd` rows.
- `src/dequant.cpp` — ggml-reference dequantizers for every supported DType.
- `src/cpu_backend.cpp` — `CpuBackendF32`: `matvec` (F32 dots straight from mmap;
  quant/F16 use a **fused dequant+dot**, one block at a time) and `expert_ffn`
  (SwiGLU). Threaded over output rows with OpenMP; **bit-for-bit identical to the
  serial path** (independent rows, fixed summation order) — this invariant is
  what makes threading/fusion checkable.
- `src/rope.cpp` + `include/moe/rope.hpp` — **NEW this session.**
  `RopeType {None,Norm,NeoX}`, `apply_rope()`, `rope_type_for_arch()`.
- `src/forward.cpp` — the M1 reference forward pass: embed → N×(RMSNorm,
  attention w/ RoPE + GQA + KV-cache, MoE FFN) → final norm → logits. Router =
  softmax over experts, top-k, weights renormalized to sum 1; optional shared
  expert added with weight 1.
- `src/moe_run.cpp` — CLI: token-ids in, logits out; `--dump`/`--ref` for oracle
  diffing; `--rope norm|neox|none` override; `--topk`, `--max-seq`.
- `src/scheduler.cpp` + `src/main.cpp` — M5 seed (LRU hot-expert cache sim),
  not on the M1 critical path.

## Changes Made This Session

- Added `moe/rope.hpp` + `src/rope.cpp`: both RoPE pairings and an
  arch→type map mirroring llama.cpp's `llama_model_rope_type` (conservative:
  `llama`/`baichuan` → Norm, everything else → NeoX).
- Loader now sets `cfg.rope_type` from `general.architecture`.
- `Runner` dispatches on `cfg.rope_type`; added optional `rope_override` ctor arg.
- `moe_run` gained `--rope norm|neox|none` and prints the active pairing.
- Tests: new `tests/test_rope.cpp` (known-answer tests for both pairings, pos=0
  identity, None no-op, arch table); `test_forward` asserts the override reaches
  the forward pass; `test_loader` asserts `llama → Norm`.
- `CMakeLists.txt` compiles `src/rope.cpp`; CI fuzz job links it too.
- README documents the per-arch RoPE behavior and the `--rope` override.
- Commits: `976bcce` (feature), `c92b5b7` (fuzz-build link fix).

## Key Decisions

- **Norm vs NeoX pairing is architecture-driven, not guessed per-run.** The GGUF
  `llama` converter permutes Q/K so Norm (consecutive pairs 2i,2i+1) reproduces
  HF's rotate-half; NeoX (halves i, i+d/2) is used by Qwen/DeepSeek. Picking the
  wrong one silently corrupts attention.
- **The arch table is deliberately conservative** (only confirmed-Norm archs
  listed) with NeoX as the default and `--rope` as the escape hatch, rather than
  fabricating a full table from memory. Extend it against llama.cpp as archs are
  confirmed.
- **Bit-exactness is the verification tool** throughout (threading, fused
  dequant). pos=0 RoPE is identity, which is why all pre-existing pinned tests
  still pass unchanged.
- Fuzzing targets **file contents** (untrusted), not CLI paths — the 3 CodeQL
  path-injection notes on operator-controlled paths were assessed low-risk and
  dismissed (no security-theater code added).

## Task Checklist

### ✅ Completed
- **M1 verified against llama.cpp** (`llama-cpp-python` 0.3.38, CPU). On the two
  `stories` llama models × 4 token sequences each: **8/8 argmax (token) match.**
  F32 (stories260K): cosine `0.9999999–1.0`, max |err| `4e-4–6e-3`. Q8_0
  (stories15M): cosine `0.9987–0.9997`, argmax matches, max |err| `0.4–0.75`.
  Forcing the wrong RoPE pairing (`--rope neox`) raises F32 error ~500× — proof
  the per-arch Norm selection is doing real work. **Reproduce:** see "M1
  verification recipe" below.
- Per-architecture RoPE (Norm/NeoX), override flag, tests, docs, CI green.
- (Earlier) GGUF loader, k-quant dequant, fused matvec, M1 forward pass, CLI,
  ctest target, CI + CodeQL + Dependabot, LICENSE/NOTICE, CONTRIBUTING.

### 🔲 Open / In Progress — **START HERE**
1. **Tighten the Q8_0 numeric error.** F32 is near-exact, but the Q8_0 path
   carries max |err| ~0.4–0.75 (cosine still ~0.999, tokens still match). Suspect
   the dequant path or accumulation precision/order vs llama.cpp. Compare
   `src/dequant.cpp` Q8_0 + the fused dot in `src/cpu_backend.cpp` against ggml.
2. **Verify the MoE path end-to-end.** The `stories` models are *dense* llama, so
   the routed-expert path (`forward.cpp` ffn()) is still only unit-tested on a
   synthetic model. Get a real MoE GGUF (Qwen3.5 / DeepSeek) and diff vs
   llama.cpp. Watch for gating convention: **DeepSeek-V3 uses sigmoid gating, not
   softmax** — ffn() will need a switch. Also note partial/`n_rot` RoPE is not
   modeled (we rotate the full head dim).
3. **Make M1 verification a CI gate.** Add a scripted dump + `--ref` check. It
   needs an *inert* reference fixture (committed `.f32` + token ids, **no vendored
   model binary** and **no network** in CI) — or a tiny from-scratch GGUF built in
   the test, like `tests/test_gguf_roundtrip.cpp` already does.

### M1 verification recipe (reproduce the oracle check)
```bash
python3.12 -m venv venv && . venv/bin/activate
pip install "numpy<2.3" llama-cpp-python \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
# dump llama.cpp's last-token logits for the SAME ids (no BOS: eval() takes raw ids)
python - <<'PY'
import numpy as np; from llama_cpp import Llama
m = Llama("stories260K.gguf", logits_all=True, n_ctx=512, verbose=False)
m.reset(); m.eval([1,2,3])
np.asarray(m.eval_logits[-1], np.float32).tofile("ref.f32")
PY
./build/moe_run stories260K.gguf --tokens 1,2,3 --ref ref.f32   # expect argmax MATCH
```
Stories GGUFs: Hugging Face `ggml-org/models-moved` (follow redirects: `curl -L`).

### ⚠️ Blockers / caveats
- M1 is verified on **dense llama** models only; the **MoE routing path is not
  yet verified against a real model** (open task #2).
- The `stories` test models live in an **ephemeral scratchpad**
  (`/tmp/claude-1000/.../scratchpad/models/…`) that a reboot/cleanup will wipe,
  as does the `llama-cpp-python` venv. Re-create both (recipe above). Do **not**
  commit model binaries or the venv.
- Partial/`n_rot` RoPE and non-softmax (sigmoid) router gating are known
  unmodeled cases that will matter for some target architectures.

## Next Steps (priority order)
1. Tighten the Q8_0 numeric error (open #1) — compare the dequant + fused dot
   against ggml; F32 is already near-exact.
2. Acquire a real MoE GGUF (Qwen3.5 / DeepSeek) and verify the routed-expert path
   end-to-end vs llama.cpp (open #2); add sigmoid gating if needed.
3. Turn M1 verification into a CI gate with an inert, network-free fixture
   (open #3).
4. Then proceed to M2/M3 optimizations per the README roadmap — each checked
   against this now-trusted oracle.

## Cross-Tool Notes
- This session used **bash, CMake, `gh` (GitHub CLI), and sanitizer/fuzzer
  toolchains**. Any continuing tool needs a shell + a C++20 toolchain (gcc or
  clang), CMake, and ideally `clang++` with libFuzzer for the fuzz job.
- `llama-cpp-python` (or a llama.cpp build) is required for the M1 oracle step —
  it is **not** currently installed in this environment; install it in an
  isolated venv.
- Reproduce CI locally before pushing: build with `-Werror` under **both** gcc
  and clang, OpenMP on and off, plus `-fsanitize=address,undefined`. All four +
  sanitizers were green this session.

## How to Restore This Session
Point your tool at the repo and read this file first, then `README.md` and
`CONTRIBUTING.md`. Or paste at the start of a new Claude conversation:
> "Load my session handoff" + the contents of `HANDOFF.md`.
