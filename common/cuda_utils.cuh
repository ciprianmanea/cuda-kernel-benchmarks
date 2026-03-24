#pragma once
#include <stdio.h>
#include <cuda_runtime.h>

// Error checking macro — use after every CUDA call
#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d — %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

// Print device info
inline void printDeviceInfo() {
    int device;
    cudaDeviceProp props;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&props, device));
    printf("Device: %s\n", props.name);
    printf("  Compute capability: %d.%d\n", props.major, props.minor);
    printf("  SMs: %d\n", props.multiProcessorCount);
    printf("  Max threads/block: %d\n", props.maxThreadsPerBlock);
    printf("  Shared memory/block: %zu KB\n", props.sharedMemPerBlock / 1024);
    printf("  Global memory: %.1f GB\n", props.totalGlobalMem / 1e9);
    printf("  Memory bus width: %d bits\n", props.memoryBusWidth);
    printf("  Peak bandwidth: %.1f GB/s\n",
           2.0 * props.memoryClockRate * (props.memoryBusWidth / 8) / 1e6);
}
