#!/bin/bash

# Modified by Natalie-Beckwith, 2026: changed
# the build script to remove the build directory
# before building, to ensure a clean build.
rm -rf build_debug

cmake -S . -B build_debug -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS_DEBUG="-g -O0" -DVACANCY_USE_OPENMP=OFF
cmake --build build_debug