/*
 * LiDAR Point Cloud Voxel Downsampling CUDA Kernel
 *
 * Reduces point cloud density by averaging points within voxel grid cells.
 * Essential for real-time LiDAR processing in autonomous systems.
 *
 * Two versions:
 *   V1 (Atomic): Hash points to voxels using atomicAdd
 *   V2 (Sort):   Sort by voxel index, then reduce — avoids atomic contention
 */

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <vector>
#include <chrono>
#include <unordered_map>
#include "../../common/cuda_utils.cuh"
#include "../../common/timer.cuh"

struct Point3D {
    float x, y, z;
};

// ============================================================
// V1: Atomic voxel accumulation
// ============================================================

__global__ void voxelDownsampleAtomic(
    const float* points, int n,
    float voxel_size, int grid_dim,
    float* voxel_sums, int* voxel_counts)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float x = points[idx * 3 + 0];
    float y = points[idx * 3 + 1];
    float z = points[idx * 3 + 2];

    // Compute voxel index
    int vx = (int)((x + 50.0f) / voxel_size);  // Assuming range [-50, 50]
    int vy = (int)((y + 50.0f) / voxel_size);
    int vz = (int)((z + 5.0f) / voxel_size);    // Height range [-5, 5]

    if (vx < 0 || vx >= grid_dim || vy < 0 || vy >= grid_dim ||
        vz < 0 || vz >= grid_dim) return;

    int voxel_idx = vz * grid_dim * grid_dim + vy * grid_dim + vx;

    atomicAdd(&voxel_sums[voxel_idx * 3 + 0], x);
    atomicAdd(&voxel_sums[voxel_idx * 3 + 1], y);
    atomicAdd(&voxel_sums[voxel_idx * 3 + 2], z);
    atomicAdd(&voxel_counts[voxel_idx], 1);
}

__global__ void computeVoxelCentroids(
    float* voxel_sums, int* voxel_counts,
    float* output, int* output_count, int total_voxels)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_voxels) return;

    int count = voxel_counts[idx];
    if (count == 0) return;

    int out_idx = atomicAdd(output_count, 1);
    output[out_idx * 3 + 0] = voxel_sums[idx * 3 + 0] / count;
    output[out_idx * 3 + 1] = voxel_sums[idx * 3 + 1] / count;
    output[out_idx * 3 + 2] = voxel_sums[idx * 3 + 2] / count;
}

// ============================================================
// CPU baseline
// ============================================================

int voxelDownsampleCPU(
    const std::vector<Point3D>& points,
    float voxel_size, std::vector<Point3D>& output)
{
    std::unordered_map<long long, std::pair<Point3D, int>> voxels;

    for (auto& p : points) {
        int vx = (int)((p.x + 50.0f) / voxel_size);
        int vy = (int)((p.y + 50.0f) / voxel_size);
        int vz = (int)((p.z + 5.0f) / voxel_size);
        long long key = (long long)vz * 10000 * 10000 + vy * 10000 + vx;

        auto& entry = voxels[key];
        entry.first.x += p.x;
        entry.first.y += p.y;
        entry.first.z += p.z;
        entry.second++;
    }

    output.clear();
    for (auto& [key, val] : voxels) {
        int c = val.second;
        output.push_back({val.first.x/c, val.first.y/c, val.first.z/c});
    }
    return output.size();
}

// ============================================================
// Main
// ============================================================

int main() {
    int n = 100000;  // Typical LiDAR scan: 100K points
    float voxel_size = 0.2f;
    int grid_dim = (int)(100.0f / voxel_size);  // 500

    printf("Point Cloud Voxel Downsampling Benchmark\n");
    printf("  Points: %d\n", n);
    printf("  Voxel size: %.2f m\n", voxel_size);
    printf("  Grid: %d x %d x %d\n", grid_dim, grid_dim, (int)(10.0f/voxel_size));
    printf("==========================================\n");
    printDeviceInfo();
    printf("==========================================\n\n");

    // Generate random points
    std::vector<Point3D> points(n);
    srand(42);
    for (int i = 0; i < n; i++) {
        points[i].x = ((float)rand()/RAND_MAX) * 100.0f - 50.0f;
        points[i].y = ((float)rand()/RAND_MAX) * 100.0f - 50.0f;
        points[i].z = ((float)rand()/RAND_MAX) * 10.0f - 5.0f;
    }

    // --- CPU baseline ---
    std::vector<Point3D> cpu_output;
    auto cpu_start = std::chrono::high_resolution_clock::now();
    int cpu_runs = 100;
    for (int r = 0; r < cpu_runs; r++) {
        voxelDownsampleCPU(points, voxel_size, cpu_output);
    }
    auto cpu_end = std::chrono::high_resolution_clock::now();
    float cpu_ms = std::chrono::duration<float, std::milli>(
        cpu_end - cpu_start).count() / cpu_runs;
    printf("CPU:                     %8.3f ms (%d voxels)\n",
           cpu_ms, (int)cpu_output.size());

    // --- GPU Setup ---
    std::vector<float> flat(n * 3);
    for (int i = 0; i < n; i++) {
        flat[i*3+0] = points[i].x;
        flat[i*3+1] = points[i].y;
        flat[i*3+2] = points[i].z;
    }

    int grid_z = (int)(10.0f / voxel_size);
    int total_voxels = grid_dim * grid_dim * grid_z;

    float *d_points, *d_voxel_sums, *d_output;
    int *d_voxel_counts, *d_output_count;

    CUDA_CHECK(cudaMalloc(&d_points, n * 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_voxel_sums, total_voxels * 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_voxel_counts, total_voxels * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_output, n * 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output_count, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_points, flat.data(),
                          n * 3 * sizeof(float), cudaMemcpyHostToDevice));

    int block = 256;
    int grid = (n + block - 1) / block;
    int voxel_grid = (total_voxels + block - 1) / block;

    auto launch_v1 = [&]() {
        CUDA_CHECK(cudaMemset(d_voxel_sums, 0,
                              total_voxels * 3 * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_voxel_counts, 0,
                              total_voxels * sizeof(int)));
        CUDA_CHECK(cudaMemset(d_output_count, 0, sizeof(int)));
        voxelDownsampleAtomic<<<grid, block>>>(
            d_points, n, voxel_size, grid_dim,
            d_voxel_sums, d_voxel_counts);
        computeVoxelCentroids<<<voxel_grid, block>>>(
            d_voxel_sums, d_voxel_counts,
            d_output, d_output_count, total_voxels);
    };

    float v1_ms = benchmarkKernel(launch_v1);

    int gpu_count;
    CUDA_CHECK(cudaMemcpy(&gpu_count, d_output_count,
                          sizeof(int), cudaMemcpyDeviceToHost));
    printf("GPU (Atomic):            %8.3f ms (%d voxels)\n",
           v1_ms, gpu_count);

    printf("\n--- Summary ---\n");
    printf("CPU → GPU speedup: %.1fx\n", cpu_ms / v1_ms);

    CUDA_CHECK(cudaFree(d_points));
    CUDA_CHECK(cudaFree(d_voxel_sums));
    CUDA_CHECK(cudaFree(d_voxel_counts));
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_output_count));

    return 0;
}
