# Contributing to moe-runner

Thanks for your interest. This is a from-scratch C++ MoE inference engine built
**correctness-first**: a slow, obviously-correct reference is the oracle every
later optimization is tested against. Contributions are judged against that bar.

## Ground rules

- **Correctness before speed.** M1 (a correct F32 reference forward pass) comes
  before quantized kernels, SIMD, threads or GPU. See the roadmap in the README.
- **ggml compatibility is a contract.** The GGUF parsing and the dequantizers
  mirror ggml's reference so ggml-produced files load bit-for-bit. Don't change
  that behavior without a matching reason and tests.
- **Untrusted input is the threat model.** A model file is attacker-controlled:
  every count, length and offset in it is hostile. Parsing code must bounds-check
  every read, use overflow-checked arithmetic, and **fail closed** (throw
  `std::runtime_error`) rather than return a partial or misdescribed result.
- **No security theater and no fabricated results.** Don't silence a warning,
  sanitizer, fuzzer or CodeQL finding with a change that only hides it. If a
  check is a false positive, dismiss it with a written justification.

## Build & test

Requires a C++20 compiler (gcc or clang) and CMake ≥ 3.20.

```bash
cmake -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Tests live in `tests/` and assert their invariants. They are compiled with
`-UNDEBUG` so `assert()` stays live even in Release — don't rely on `assert`
having side effects, and don't disable that.

## Before you open a PR

CI must be green. It runs, and you should reproduce locally what's relevant:

1. **No warnings.** CI builds with `-Wall -Wextra -Werror` on gcc and clang,
   Debug and Release. Keep the tree warning-clean.
2. **Sanitizers.** The suite runs under AddressSanitizer + UndefinedBehaviorSanitizer:
   ```bash
   cmake -B build-san -DCMAKE_BUILD_TYPE=Debug \
     -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-sanitize-recover=all -g" \
     -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined"
   cmake --build build-san -j && ctest --test-dir build-san --output-on-failure
   ```
3. **Fuzz the parser** if you touch `loader.cpp` (or add untrusted-input parsing):
   ```bash
   clang++ -std=c++20 -g -O1 -fsanitize=fuzzer,address,undefined \
     -fno-sanitize-recover=all -Iinclude \
     src/tensor.cpp src/loader.cpp fuzz/fuzz_loader.cpp -o fuzz_loader
   ./fuzz_loader -max_total_time=120
   ```
4. **New behavior needs a test.** Add it to the relevant `tests/*.cpp` and wire
   it into `tests/CMakeLists.txt`. Prefer tests whose expected output is derived
   independently (hand-computed, or a reducible case) over snapshots of current
   output — see `tests/test_dequant.cpp` (known-answer tests) and
   `tests/test_forward.cpp` (pos-0 / zeroed-weight reductions) for the style.

## Layout & style

- Headers in `include/moe/`, implementation in `src/`, tests in `tests/`.
- Keep the engine's forward pass written once against the `Backend` interface;
  don't bake a specific backend into it.
- Read untrusted scalar fields with `memcpy` at byte offsets, not struct casts
  over the mmap (alignment + aliasing). The codebase assumes a little-endian host
  and `static_assert`s it where it matters.
- Match the surrounding style (4-space indent, `snake_case` functions, `moe`
  namespace, anonymous-namespace helpers in `.cpp` files).

## Adding a quantization type

Touch all of these together, or the type is half-supported:

1. `include/moe/tensor.hpp` — add the `DType` enum value.
2. `src/tensor.cpp` — add its `block_geom()` (elements/bytes per block).
3. `src/loader.cpp` — map the ggml type id to it in `ggml_type_info`.
4. `src/dequant.cpp` — add the ggml-reference dequantizer.
5. `tests/test_dequant.cpp` — add a known-answer test.

If the dequantizer is transcribed from ggml, keep the ggml attribution in
`NOTICE` accurate.

## Verifying against a reference model

M1's bar is *token-match a known-good impl*. Use `moe_run` to diff logits
against llama.cpp on the same token ids — see the README's
"Run a model & verify M1" section. A large error or differing argmax usually
means a model-specific convention in `forward.hpp` (RoPE type, router gating)
needs adjusting, not a wiring bug.

## Commits & PRs

- Write clear, imperative commit subjects (e.g. "Add Q5_K dequantizer"); explain
  the *why* in the body when it isn't obvious.
- Keep PRs focused. Describe what changed, how you verified it, and any
  convention assumptions you made.
- CI (build matrix, sanitizers, fuzz, CodeQL) must pass before merge.

By contributing you agree your contributions are licensed under the project's
MIT License (see `LICENSE`).
