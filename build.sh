#!/bin/bash

# removes the build directory, convigures the built for build directory
# and runs build.sh to build the project
rm -rf build

cmake -S . -B build # -DVACANCY_USE_OPENMP=OFF 
cmake --build build