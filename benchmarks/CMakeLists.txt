# Copyright © 2026 Akreon LLC
# SPDX-License-Identifier: Apache-2.0

set(CONVEX_BENCH_SIZES "2;4" CACHE STRING "Decision dimensions or PSD orders")
foreach(n IN LISTS CONVEX_BENCH_SIZES)
  add_executable(convex_bench_${n} src/main.cpp)
  target_link_libraries(convex_bench_${n} PRIVATE Akreon::Convex)
  target_compile_definitions(convex_bench_${n} PRIVATE BENCH_SIZE=${n})
  if(APPLE)
    target_link_options(convex_bench_${n} PRIVATE "LINKER:-stack_size,0x4000000")
  endif()
endforeach()
add_library(convex_heap SHARED src/heap.cpp)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME benchmark_reporting
  COMMAND ${Python3_EXECUTABLE} -B -m unittest discover -s ${CMAKE_CURRENT_SOURCE_DIR})
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/toolchain.txt"
  "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} ${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_RELEASE}")

option(CONVEX_PROFILE_PHASES "Collect IPM phase timings in diagnostic builds" OFF)
option(CONVEX_PROFILE_CASES "Use canonical profiling workloads" OFF)
if(CONVEX_PROFILE_CASES)
  foreach(n IN LISTS CONVEX_BENCH_SIZES)
    target_compile_definitions(convex_bench_${n} PRIVATE BENCH_STUDY)
    if(CONVEX_PROFILE_PHASES)
      target_compile_definitions(convex_bench_${n} PRIVATE BENCH_PHASES)
    endif()
  endforeach()
endif()

option(CONVEX_TRAJECTORY "Build raw-conic trajectory benchmark drivers" OFF)
option(CONVEX_PARAMETRIC "Build high-level DCP surrogate benchmark drivers" OFF)

# Keep correctness smoke gates on small, fully validated cases. Larger
# numerical failures remain visible in full benchmark CSV/dashboard output.
set(CONVEX_PARAMETRIC_SMOKE_SIZES "2;4")
set(CONVEX_PARAMETRIC_DRIVER_SIZES ${CONVEX_BENCH_SIZES})
foreach(n IN LISTS CONVEX_PARAMETRIC_SMOKE_SIZES)
  if(NOT n IN_LIST CONVEX_PARAMETRIC_DRIVER_SIZES)
    list(APPEND CONVEX_PARAMETRIC_DRIVER_SIZES ${n})
  endif()
endforeach()

if(CONVEX_TRAJECTORY)
  foreach(n IN LISTS CONVEX_PARAMETRIC_DRIVER_SIZES)
    add_executable(trajectory_${n} src/trajectory.cpp)
    target_link_libraries(trajectory_${n} PRIVATE Akreon::Convex ${CMAKE_DL_LIBS})
    target_compile_definitions(trajectory_${n} PRIVATE BENCH_SIZE=${n})
    if(APPLE)
      target_link_options(trajectory_${n} PRIVATE "LINKER:-stack_size,0x4000000")
    endif()
  endforeach()
  add_test(NAME trajectory_smoke
    COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/trajectory.py
            --verify-smoke --skip-build --build-dir ${CMAKE_BINARY_DIR} --ticks 8 --sizes ${CONVEX_PARAMETRIC_SMOKE_SIZES}
            --output ${CMAKE_CURRENT_BINARY_DIR}/trajectory-smoke)
endif()

if(CONVEX_PARAMETRIC)
  foreach(n IN LISTS CONVEX_PARAMETRIC_DRIVER_SIZES)
    add_executable(surrogate_${n} src/surrogate.cpp)
    target_link_libraries(surrogate_${n} PRIVATE Akreon::Convex)
    target_compile_definitions(surrogate_${n} PRIVATE BENCH_SIZE=${n})
    if(APPLE)
      target_link_options(surrogate_${n} PRIVATE "LINKER:-stack_size,0x4000000")
    endif()
  endforeach()
  add_test(NAME surrogate_smoke
    COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/surrogate.py
            --verify-smoke --skip-build --build-dir ${CMAKE_BINARY_DIR} --ticks 8 --sizes ${CONVEX_PARAMETRIC_SMOKE_SIZES}
            --output ${CMAKE_CURRENT_BINARY_DIR}/surrogate-smoke.json)
endif()
