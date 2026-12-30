# Copyright © 2025-2026 Akreon LLC
# SPDX-License-Identifier: Apache-2.0

if(AKREON_CONVEX_ENABLE_SANITIZERS)
  if(NOT TARGET Akreon::LinalgSanitizers)
    message(FATAL_ERROR "AKREON_CONVEX_ENABLE_SANITIZERS requires Akreon::LinalgSanitizers from Linalg v0.4.2 or later. Use FETCHCONTENT_SOURCE_DIR_AKREON_LINALG or update the installed Linalg package.")
  endif()
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$" OR
      CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    message(FATAL_ERROR "AKREON_CONVEX_ENABLE_SANITIZERS requires GCC or Clang with a GNU-compatible driver")
  endif()
endif()

function(akreon_test_options target)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(${target} PRIVATE -fconstexpr-depth=65536 -fconstexpr-steps=2000000000)
  elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(${target} PRIVATE -fconstexpr-depth=65536 -fconstexpr-ops-limit=2000000000)
  endif()
  if(AKREON_CONVEX_ENABLE_SANITIZERS)
    target_link_libraries(${target} PRIVATE Akreon::LinalgSanitizers)
  endif()
  target_compile_definitions(${target} PRIVATE AKREON_REPORT_OUTPUT)
endfunction()

if(BUILD_UNIT_TESTS)
  include(FetchContent)
  find_package(Catch2 3 CONFIG QUIET)
  if(NOT TARGET Catch2::Catch2WithMain)
    FetchContent_Declare(Catch2 GIT_REPOSITORY https://github.com/catchorg/Catch2.git GIT_TAG v3.8.1)
    FetchContent_MakeAvailable(Catch2)
  endif()

  add_executable(newton_system_test unit/newton_system_test.cpp)
  target_link_libraries(newton_system_test PRIVATE Akreon::Convex Catch2::Catch2WithMain)
  akreon_test_options(newton_system_test)
  add_test(NAME newton_system_test COMMAND newton_system_test)

  add_executable(cone_test unit/cone_test.cpp)
  target_link_libraries(cone_test PRIVATE Akreon::Convex Akreon::ConvexTestSupport Catch2::Catch2WithMain)
  akreon_test_options(cone_test)
  add_test(NAME cone_test COMMAND cone_test)

  add_executable(complementarity_test unit/complementarity_test.cpp)
  target_link_libraries(complementarity_test PRIVATE Akreon::Convex Akreon::ConvexTestSupport Catch2::Catch2WithMain)
  akreon_test_options(complementarity_test)
  add_test(NAME complementarity_test COMMAND complementarity_test)

  add_executable(convex_fn_test unit/convex_fn_test.cpp)
  target_link_libraries(convex_fn_test PRIVATE Akreon::Convex Akreon::ConvexTestSupport Catch2::Catch2WithMain)
  akreon_test_options(convex_fn_test)
  add_test(NAME convex_fn_test COMMAND convex_fn_test)

  add_executable(convex_prob_test unit/convex_prob_test.cpp)
  target_link_libraries(convex_prob_test PRIVATE Akreon::Convex Akreon::ConvexTestSupport Catch2::Catch2WithMain)
  akreon_test_options(convex_prob_test)
  add_test(NAME convex_prob_test COMMAND convex_prob_test)

  add_executable(convex_set_test unit/convex_set_test.cpp)
  target_link_libraries(convex_set_test PRIVATE Akreon::Convex Akreon::ConvexTestSupport Catch2::Catch2WithMain)
  akreon_test_options(convex_set_test)
  add_test(NAME convex_set_test COMMAND convex_set_test)

  add_executable(lp_test unit/lp_test.cpp)
  target_link_libraries(lp_test PRIVATE Akreon::Convex Akreon::ConvexTestSupport Catch2::Catch2WithMain)
  akreon_test_options(lp_test)
  add_test(NAME lp_test COMMAND lp_test)

  add_executable(qp_test unit/qp_test.cpp)
  target_link_libraries(qp_test PRIVATE Akreon::Convex Akreon::ConvexTestSupport Catch2::Catch2WithMain)
  akreon_test_options(qp_test)
  add_test(NAME qp_test COMMAND qp_test)

  add_executable(sdp_test unit/sdp_test.cpp)
  target_link_libraries(sdp_test PRIVATE Akreon::Convex Akreon::ConvexTestSupport Catch2::Catch2WithMain)
  akreon_test_options(sdp_test)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU"
      AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 16
      AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 17)
    # GCC 16 speculatively constant-evaluates runtime PSD solves with the
    # suite's two-billion-op budget. Bound that work here: canonicalization
    # stays constexpr, while these SDP solves already execute at runtime.
    target_compile_options(sdp_test PRIVATE -fconstexpr-ops-limit=1000000)
  endif()
  add_test(NAME sdp_test COMMAND sdp_test)

  add_executable(socp_test unit/socp_test.cpp)
  target_link_libraries(socp_test PRIVATE Akreon::Convex Akreon::ConvexTestSupport Catch2::Catch2WithMain)
  akreon_test_options(socp_test)
  add_test(NAME socp_test COMMAND socp_test)

endif()

if(BUILD_FUNCTIONAL_TESTS)
  add_executable(lp_fuzz_test functional/lp_fuzz_test.cpp)
  target_link_libraries(lp_fuzz_test PRIVATE Akreon::Convex Akreon::ConvexTestSupport)
  akreon_test_options(lp_fuzz_test)
  add_test(NAME lp_fuzz_test COMMAND lp_fuzz_test)

  add_executable(qp_fuzz_test functional/qp_fuzz_test.cpp)
  target_link_libraries(qp_fuzz_test PRIVATE Akreon::Convex Akreon::ConvexTestSupport)
  akreon_test_options(qp_fuzz_test)
  add_test(NAME qp_fuzz_test COMMAND qp_fuzz_test)

  add_executable(quad_form_fuzz functional/quad_form_fuzz.cpp)
  target_link_libraries(quad_form_fuzz PRIVATE Akreon::Convex Akreon::ConvexTestSupport)
  akreon_test_options(quad_form_fuzz)
  add_test(NAME quad_form_fuzz COMMAND quad_form_fuzz)

  add_executable(sdp_fuzz_test functional/sdp_fuzz_test.cpp)
  target_link_libraries(sdp_fuzz_test PRIVATE Akreon::Convex Akreon::ConvexTestSupport)
  akreon_test_options(sdp_fuzz_test)
  add_test(NAME sdp_fuzz_test COMMAND sdp_fuzz_test)
endif()
add_test(NAME ctad_self_nesting_check COMMAND ${CMAKE_COMMAND} -DSOURCE_DIR=${PROJECT_SOURCE_DIR} -P ${CMAKE_CURRENT_SOURCE_DIR}/util/check_ctad_self_nesting.cmake)
