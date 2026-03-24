/*
 * Image Histogram CUDA Kernels
 *
 * Computes per-channel histogram for exposure/brightness analysis.
 * Useful for auto-exposure in camera pipelines and image quality monitoring.
 *
 * Two versions:
 *   V1 (Global atomic): Each thread atomicAdd to global histogram
 *   V2 (Shared memory): Accumulate in shared memory, then reduce
 */

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <chrono>
#include "../../common/cuda_utils.cuh"
#include "../../common/timer.cuh"

#define NUM_BINS 256

// ============================================================
// V1: Global atomics (slow due to contention)
// ============================================================

__global__ void histogramGlobal(
    const unsigned char* img, int n, int* hist)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    atomicAdd(&hist[img[idx]], 1);
}

// ============================================================
// V2: Shared memory reduction (much less contention)
// ============================================================

__global__ void histogramShared(
    const unsigned char* img, int n, int* hist)
{
    __shared__ int local_hist[NUM_BINS];

    // Initialize shared memory
    if (threadIdx.x < NUM_BINS)
        local_hist[threadIdx.x] = 0;
    __syncthreads();

    // Accumulate in shared memory
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        atomicAdd(&local_hist[img[idx]], 1);
    }
    __syncthreads();

    // Write shared → global
    if (threadIdx.x < NUM_BINS) {
        atomicAdd(&hist[threadIdx.x], local_hist[threadIdx.x]);
    }
}

// ============================================================
// CPU baseline
// ============================================================

void histogramCPU(const unsigned char* img, int n, int* hist) {
    memset(hist, 0, NUM_BINS * sizeof(int));
    for (int i = 0; i < n; i++)
        hist[img[i]]++;
}

// ============================================================
// Main
// ============================================================

int main() {
    int width = 1920, height = 1080;
    int n = width * height;  // Single channel for simplicity

    printf("Image Histogram Benchmark\n");
    printf("  Image: %dx%d (%d pixels)\n", width, height, n);
    printf("  Bins: %d\n", NUM_BINS);
    printf("==========================================\n");
    printDeviceInfo();
    printf("==========================================\n\n");

    // Generate random image
    unsigned char* h_img = (unsigned char*)malloc(n);
    int h_hist_cpu[NUM_BINS];
    int h_hist_gpu[NUM_BINS];
    srand(42);
    for (int i = 0; i < n; i++)
        h_img[i] = rand() % 256;

    // --- CPU baseline ---
    auto cpu_start = std::chrono::high_resolution_clock::now();
    int cpu_runs = 1000;
    for (int r = 0; r < cpu_runs; r++)
        histogramCPU(h_img, n, h_hist_cpu);
    auto cpu_end = std::chrono::high_resolution_clock::now();
    float cpu_ms = std::chrono::duration<float, std::milli>(
        cpu_end - cpu_start).count() / cpu_runs;
    printf("CPU:                     %8.3f ms\n", cpu_ms);

    // --- GPU setup ---
    unsigned char* d_img;
    int *d_hist;
    CUDA_CHECK(cudaMalloc(&d_img, n));
    CUDA_CHECK(cudaMalloc(&d_hist, NUM_BINS * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_img, h_img, n, cudaMemcpyHostToDevice));

    int block = 256;
    int grid = (n + block - 1) / block;

    // --- V1: Global atomics ---
    auto launch_v1 = [&]() {
        CUDA_CHECK(cudaMemset(d_hist, 0, NUM_BINS * sizeof(int)));
        histogramGlobal<<<grid, block>>>(d_img, n, d_hist);
    };
    float v1_ms = benchmarkKernel(launch_v1);
    printf("GPU V1 (Global atomic):  %8.3f ms\n", v1_ms);

    // --- V2: Shared memory ---
    auto launch_v2 = [&]() {
        CUDA_CHECK(cudaMemset(d_hist, 0, NUM_BINS * sizeof(int)));
        histogramShared<<<grid, block>>>(d_img, n, d_hist);
    };
    float v2_ms = benchmarkKernel(launch_v2);

    // Verify
    CUDA_CHECK(cudaMemcpy(h_hist_gpu, d_hist,
                          NUM_BINS * sizeof(int), cudaMemcpyDeviceToHost));

    // Quick verification
    launch_v2();  // Run once more for verification
    CUDA_CHECK(cudaMemset(d_hist, 0, NUM_BINS * sizeof(int)));
    histogramShared<<<grid, block>>>(d_img, n, d_hist);
    CUDA_CHECK(cudaMemcpy(h_hist_gpu, d_hist,
                          NUM_BINS * sizeof(int), cudaMemcpyDeviceToHost));

    int errors = 0;
    for (int i = 0; i < NUM_BINS; i++) {
        if (h_hist_cpu[i] != h_hist_gpu[i]) errors++;
    }
    printf("GPU V2 (Shared memory):  %8.3f ms (errors: %d)\n", v2_ms, errors);

    printf("\n--- Summary ---\n");
    printf("CPU → GPU V1 speedup: %.1fx\n", cpu_ms / v1_ms);
    printf("CPU → GPU V2 speedup: %.1fx\n", cpu_ms / v2_ms);
    printf("V1 → V2 speedup: %.2fx (shared memory optimization)\n", v1_ms / v2_ms);

    CUDA_CHECK(cudaFree(d_img));
    CUDA_CHECK(cudaFree(d_hist));
    free(h_img);

    return 0;
}
