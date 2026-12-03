#!/bin/bash
make || exit -1
mkdir -p build
cd build
cmake .. || exit -1
make || exit -1
cmake --install . --prefix "$PWD/test-install" || exit -1
cmake -S ../tests/cmake-consumer -B test-consumer \
  -DDLPACK_INSTALL_PREFIX="$PWD/test-install" || exit -1
cmake --build test-consumer || exit -1
