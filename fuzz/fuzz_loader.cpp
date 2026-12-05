// libFuzzer harness for the GGUF loader — the engine's untrusted-input surface.
// load_gguf() mmaps a path, so we persist the fuzz bytes to a file and parse
// them. Thrown std::runtime_error (rejected malformed input) is expected and
// ignored; the sanitizers catch what matters: OOB reads, overflow, bad frees.
#include "moe/loader.hpp"
#include <cstdint>
#include <cstddef>
#include <fstream>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    const char* path = "./moe_fuzz_input.gguf";
    { std::ofstream f(path, std::ios::binary | std::ios::trunc);
      f.write(reinterpret_cast<const char*>(data), std::streamsize(size)); }
    try { auto mf = moe::load_gguf(path); (void)mf; } catch (...) {}
    return 0;
}
