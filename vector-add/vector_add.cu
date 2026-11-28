#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "GPU error: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

// This kernel runs on the GPU. Each thread adds one pair of numbers.
__global__ void add(const int* a, const int* b, int* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

int main() {
    constexpr int n = 1025;
    constexpr int threads = 256;
    const int blocks = (n + threads - 1) / threads;

    // Prepare two input arrays in CPU memory.
    int a[n], b[n], c[n];
    for (int i = 0; i < n; ++i) {
        a[i] = i;
        b[i] = 2 * i;
    }

    // Allocate three arrays in GPU memory and copy over the inputs.
    int *da, *db, *dc;
    check(cudaMalloc(&da, sizeof(a)));
    check(cudaMalloc(&db, sizeof(b)));
    check(cudaMalloc(&dc, sizeof(c)));
    check(cudaMemcpy(da, a, sizeof(a), cudaMemcpyHostToDevice));
    check(cudaMemcpy(db, b, sizeof(b), cudaMemcpyHostToDevice));

    // Launch the kernel, wait for it, and copy the result back.
    add<<<blocks, threads>>>(da, db, dc, n);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(c, dc, sizeof(c), cudaMemcpyDeviceToHost));

    check(cudaFree(da));
    check(cudaFree(db));
    check(cudaFree(dc));

    // Compare every GPU result with the sum calculated on the CPU.
    for (int i = 0; i < n; ++i) {
        if (c[i] != a[i] + b[i]) {
            std::fprintf(stderr, "Mismatch at index %d\n", i);
            return 1;
        }
    }
    std::printf("PASS: %d sums match. Last sum: %d\n", n, c[n - 1]);
}
