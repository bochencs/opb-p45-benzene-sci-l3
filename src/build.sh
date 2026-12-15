set -eu
mkdir -p scratch out queue
build() {
    nvcc -std=c++17 -arch="${CUDA_ARCH:-sm_80}" -O3 -Xcompiler=-fPIC,-fopenmp,-march=native -shared "$1.cu" -o "$2.so"
}
build engine engine
build couples transfer
build deep deep
build partners partners
