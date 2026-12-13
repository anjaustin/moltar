#!/bin/bash
set -eu

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${MOLTAR_MINIMAL_BUILD_DIR:-$ROOT/build/minimal}"
EXECUTORCH_BUILD_DIR="${EXECUTORCH_BUILD_DIR:-$ROOT/research/spaceghost/executorch/cmake-out-android-ni}"
mkdir -p "$BUILD_DIR"

cat > "$BUILD_DIR/CMakeLists.txt" << EOF
cmake_minimum_required(VERSION 3.19)
project(minimal_integrated_runner)
set(CMAKE_CXX_STANDARD 17)

add_library(minimal_runner STATIC
  "$ROOT/research/brack/executorch_softchip_ops/ni_attention_op.cpp"
)
target_include_directories(minimal_runner PRIVATE
  "$EXECUTORCH_BUILD_DIR/include"
)
target_link_libraries(minimal_runner
  "$EXECUTORCH_BUILD_DIR/libexecutorch.a"
)
EOF
printf 'Generated %s/CMakeLists.txt\n' "$BUILD_DIR"
