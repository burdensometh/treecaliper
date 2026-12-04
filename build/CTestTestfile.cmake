# CMake generated Testfile for 
# Source directory: /workspace/76-treecaliper-04
# Build directory: /workspace/76-treecaliper-04/build
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test([=[treecaliper_tests]=] "/workspace/76-treecaliper-04/build/treecaliper_tests")
set_tests_properties([=[treecaliper_tests]=] PROPERTIES  _BACKTRACE_TRIPLES "/workspace/76-treecaliper-04/CMakeLists.txt;19;add_test;/workspace/76-treecaliper-04/CMakeLists.txt;0;")
add_test([=[treecaliper_legacy_workload]=] "/workspace/76-treecaliper-04/build/treecaliper_workload" "/workspace/76-treecaliper-04/fixtures/models/mixed-v2.tcm")
set_tests_properties([=[treecaliper_legacy_workload]=] PROPERTIES  _BACKTRACE_TRIPLES "/workspace/76-treecaliper-04/CMakeLists.txt;24;add_test;/workspace/76-treecaliper-04/CMakeLists.txt;0;")
add_test([=[treecaliper_parallel_workload]=] "/workspace/76-treecaliper-04/build/treecaliper_workload" "parallel" "/workspace/76-treecaliper-04/fixtures/models/representative-large.tcm" "rows=8" "repeats=1" "threads=1,2,4")
set_tests_properties([=[treecaliper_parallel_workload]=] PROPERTIES  _BACKTRACE_TRIPLES "/workspace/76-treecaliper-04/CMakeLists.txt;26;add_test;/workspace/76-treecaliper-04/CMakeLists.txt;0;")
add_test([=[treecaliper_synth_workload]=] "/workspace/76-treecaliper-04/build/treecaliper_workload" "synth" "rows=6" "repeats=1" "threads=1,2,4" "cancel_pairs=32" "deep_trees=48" "deep_depth=32" "bush_trees=16" "bush_levels=3")
set_tests_properties([=[treecaliper_synth_workload]=] PROPERTIES  _BACKTRACE_TRIPLES "/workspace/76-treecaliper-04/CMakeLists.txt;30;add_test;/workspace/76-treecaliper-04/CMakeLists.txt;0;")
