#!/bin/bash

# Modified by Natalie-Beckwith, 2026: changed
# the build script to remove the build directory
# before building, to ensure a clean build.
rm -rf build

cmake -S . -B build # -DVACANCY_USE_OPENMP=OFF 
cmake --build build