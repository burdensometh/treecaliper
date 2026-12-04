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
add_executable(treecaliper_cli src/app/main.cpp)
target_link_libraries(treecaliper_cli PRIVATE treecaliper)
enable_testing()
add_executable(treecaliper_tests tests/test_main.cpp)
target_link_libraries(treecaliper_tests PRIVATE treecaliper)
target_compile_definitions(treecaliper_tests PRIVATE TREECALIPER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME treecaliper_tests COMMAND treecaliper_tests)
add_executable(treecaliper_workload benchmarks/workload.cpp)
target_link_libraries(treecaliper_workload PRIVATE treecaliper)

# Revision-pinned model repository native tests (header-only component).
add_executable(treecaliper_repository_tests tests/test_repository.cpp)
target_link_libraries(treecaliper_repository_tests PRIVATE treecaliper)
target_compile_definitions(treecaliper_repository_tests PRIVATE TREECALIPER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME treecaliper_repository_tests COMMAND treecaliper_repository_tests)

