# Unit / integration tests, run via `ctest`. Each links the moe_core library
# (which propagates the include/ dir) and inherits the top-level warning flags.
set(MOE_TESTS
  test_loader
  test_dequant
  test_backend
  test_forward
  test_gguf_roundtrip
)

foreach(t ${MOE_TESTS})
  add_executable(${t} ${t}.cpp)
  target_link_libraries(${t} PRIVATE moe_core)
  add_test(NAME ${t} COMMAND ${t} WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
endforeach()
