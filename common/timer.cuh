#pragma once
#include <cuda_runtime.h>
#include <stdio.h>

// GPU timer using CUDA events
struct GpuTimer {
    cudaEvent_t start, stop;

    GpuTimer() {
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
    }

    ~GpuTimer() {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }

    void begin(cudaStream_t stream = 0) {
        cudaEventRecord(start, stream);
    }

    float end(cudaStream_t stream = 0) {
        cudaEventRecord(stop, stream);
        cudaEventSynchronize(stop);
        float ms = 0;
        cudaEventElapsedTime(&ms, start, stop);
        return ms;
    }
};

// Run a kernel multiple times and return average time in ms
template<typename Func>
float benchmarkKernel(Func kernel_launch, int warmup = 10, int runs = 100) {
    // Warmup
    for (int i = 0; i < warmup; i++) kernel_launch();
    cudaDeviceSynchronize();

    GpuTimer timer;
    timer.begin();
    for (int i = 0; i < runs; i++) kernel_launch();
    float total_ms = timer.end();

    return total_ms / runs;
}
