cmake_minimum_required(VERSION 3.20)
project(moe_runner LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-Wall -Wextra -O3 -march=native)

# Optional CUDA backend (M4+). Enable with: cmake -DMOE_CUDA=ON
option(MOE_CUDA "Build the CUDA GPU backend" OFF)
if(MOE_CUDA)
  enable_language(CUDA)
  add_compile_definitions(MOE_CUDA=1)
endif()

add_library(moe_core
  src/tensor.cpp
  src/scheduler.cpp
  src/loader.cpp
  src/dequant.cpp
  src/cpu_backend.cpp
  src/rope.cpp
  src/forward.cpp
)
target_include_directories(moe_core PUBLIC include)

# Optional OpenMP: parallelizes the CPU backend's matvec over output rows.
# Absent, the engine builds and runs serially (pragmas compile out).
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
  target_link_libraries(moe_core PUBLIC OpenMP::OpenMP_CXX)
  message(STATUS "OpenMP found: CPU backend will use ${OpenMP_CXX_FLAGS}")
else()
  message(STATUS "OpenMP not found: CPU backend runs single-threaded")
endif()

add_executable(moe_sched_sim src/main.cpp)
target_link_libraries(moe_sched_sim PRIVATE moe_core)

add_executable(moe_run src/moe_run.cpp)
target_link_libraries(moe_run PRIVATE moe_core)

option(MOE_BUILD_TESTS "Build unit/integration tests (ctest)" ON)
if(MOE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

# find_package(Threads REQUIRED)            # uncomment at M3
# target_link_libraries(moe_core PUBLIC Threads::Threads)
