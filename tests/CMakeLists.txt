# Unit / integration tests, run via `ctest`. Each links the moe_core library
# (which propagates the include/ dir) and inherits the top-level warning flags.
set(MOE_TESTS
  test_loader
  test_dequant
  test_backend
  test_forward
  test_gguf_roundtrip
  test_threads
  test_fused
  test_rope
)

foreach(t ${MOE_TESTS})
  add_executable(${t} ${t}.cpp)
  target_link_libraries(${t} PRIVATE moe_core)
  # These suites assert() their checks. Release defines NDEBUG, which would
  # strip every assert and make the tests pass vacuously, so keep assertions
  # live in the test binaries regardless of build type.
  target_compile_options(${t} PRIVATE -UNDEBUG)
  add_test(NAME ${t} COMMAND ${t} WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
endforeach()
