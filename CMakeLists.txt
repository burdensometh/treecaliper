cmake_minimum_required(VERSION 3.20)
project(treecaliper VERSION 0.1.0 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
add_library(treecaliper
  src/model/model.cpp src/feature/feature.cpp src/compile/compiler.cpp
  src/infer/predictor.cpp src/path/evidence.cpp src/reference/reference.cpp)
target_include_directories(treecaliper PUBLIC include)
target_compile_options(treecaliper PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall;-Wextra;-Wpedantic>)
find_package(Threads REQUIRED)
target_link_libraries(treecaliper PUBLIC Threads::Threads)
add_executable(treecaliper_cli src/app/main.cpp)
target_link_libraries(treecaliper_cli PRIVATE treecaliper)
enable_testing()
add_executable(treecaliper_tests tests/test_main.cpp)
target_link_libraries(treecaliper_tests PRIVATE treecaliper)
target_compile_definitions(treecaliper_tests PRIVATE TREECALIPER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME treecaliper_tests COMMAND treecaliper_tests)
add_executable(treecaliper_workload benchmarks/workload.cpp)
target_link_libraries(treecaliper_workload PRIVATE treecaliper)
# Reproducible representative workloads. The parallel/synth check exits non-zero
# if cross-thread determinism or reference agreement ever breaks.
add_test(NAME treecaliper_legacy_workload
  COMMAND treecaliper_workload "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/models/mixed-v2.tcm")
add_test(NAME treecaliper_parallel_workload
  COMMAND treecaliper_workload parallel
    "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/models/representative-large.tcm"
    rows=8 repeats=1 threads=1,2,4)
add_test(NAME treecaliper_synth_workload
  COMMAND treecaliper_workload synth
    rows=6 repeats=1 threads=1,2,4
    cancel_pairs=32 deep_trees=48 deep_depth=32 bush_trees=16 bush_levels=3)

