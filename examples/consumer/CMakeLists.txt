# Copyright © 2026 Akreon LLC
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.30)
project(AkreonConvexConsumer LANGUAGES CXX)
find_package(AkreonConvex 0.1 CONFIG REQUIRED)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE Akreon::Convex)
enable_testing()
add_test(NAME consumer COMMAND consumer)
