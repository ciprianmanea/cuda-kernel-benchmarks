/*
 * Non-Maximum Suppression (NMS) CUDA Kernels
 *
 * After object detection, you have thousands of overlapping bounding boxes.
 * NMS removes redundant boxes, keeping only the best detection per object.
 *
 * Two versions:
 *   V1 (Naive):     Compute IoU matrix on GPU, sequential suppression
 *   V2 (Parallel):  Bitmask-based parallel NMS (used in Detectron2/TensorRT)
 */

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <vector>
#include <chrono>
#include "../../common/cuda_utils.cuh"
#include "../../common/timer.cuh"

#define MAX_DETECTIONS 8400  // YOLOv8 outputs 8400 proposals
#define NMS_BLOCK_SIZE 64    // Process 64 boxes per thread block

struct Box {
    float x1, y1, x2, y2, score;
    int class_id;
};

// ============================================================
// Device helper: compute IoU between two boxes
// ============================================================

__device__ __forceinline__ float computeIoU(
    float ax1, float ay1, float ax2, float ay2,
    float bx1, float by1, float bx2, float by2)
{
    float xx1 = fmaxf(ax1, bx1);
    float yy1 = fmaxf(ay1, by1);
    float xx2 = fminf(ax2, bx2);
    float yy2 = fminf(ay2, by2);
    float w = fmaxf(0.0f, xx2 - xx1);
    float h = fmaxf(0.0f, yy2 - yy1);
    float inter = w * h;
    float area_a = (ax2 - ax1) * (ay2 - ay1);
    float area_b = (bx2 - bx1) * (by2 - by1);
    return inter / (area_a + area_b - inter + 1e-6f);
}

// ============================================================
// V1: Naive — compute full IoU matrix, suppress on CPU
// ============================================================

__global__ void iouMatrixKernel(
    const float* boxes, int n, float* iou_matrix)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= n || j >= n || i >= j) return;

    float iou = computeIoU(
        boxes[i*4+0], boxes[i*4+1], boxes[i*4+2], boxes[i*4+3],
        boxes[j*4+0], boxes[j*4+1], boxes[j*4+2], boxes[j*4+3]);

    iou_matrix[i * n + j] = iou;
    iou_matrix[j * n + i] = iou;  // Symmetric
}

// ============================================================
// V2: Parallel bitmask NMS (inspired by Detectron2/TorchVision)
//
// Each thread block computes IoU between one "row block" and
// one "column block" of boxes, storing results as a bitmask.
// Final suppression uses the bitmasks on CPU.
// ============================================================

__global__ void nmsParallelKernel(
    const float* boxes, int n, float threshold,
    unsigned long long* mask)
{
    int row_block = blockIdx.y;
    int col_block = blockIdx.x;

    // Each block handles NMS_BLOCK_SIZE boxes in each dimension
    int row_start = row_block * NMS_BLOCK_SIZE;
    int col_start = col_block * NMS_BLOCK_SIZE;

    int row_idx = row_start + threadIdx.x;

    if (row_idx >= n) return;

    // Load this thread's box
    float x1 = boxes[row_idx * 4 + 0];
    float y1 = boxes[row_idx * 4 + 1];
    float x2 = boxes[row_idx * 4 + 2];
    float y2 = boxes[row_idx * 4 + 3];

    // Compute IoU with all boxes in the column block
    unsigned long long bits = 0;
    int end = min(col_start + NMS_BLOCK_SIZE, n);

    for (int j = col_start; j < end; j++) {
        float iou = computeIoU(x1, y1, x2, y2,
                               boxes[j*4+0], boxes[j*4+1],
                               boxes[j*4+2], boxes[j*4+3]);
        if (iou > threshold) {
            bits |= (1ULL << (j - col_start));
        }
    }

    int num_blocks = (n + NMS_BLOCK_SIZE - 1) / NMS_BLOCK_SIZE;
    mask[row_idx * num_blocks + col_block] = bits;
}

// CPU-side suppression using bitmasks from V2
std::vector<int> nmsWithBitmasks(
    unsigned long long* mask, const float* scores,
    int n, int num_blocks)
{
    std::vector<unsigned long long> suppressed(num_blocks, 0);
    std::vector<int> keep;

    // Boxes should already be sorted by score descending
    for (int i = 0; i < n; i++) {
        int block_idx = i / NMS_BLOCK_SIZE;
        int bit_idx = i % NMS_BLOCK_SIZE;

        // Check if this box is suppressed
        if (suppressed[block_idx] & (1ULL << bit_idx)) continue;

        keep.push_back(i);

        // Suppress all boxes that overlap with this one
        for (int b = 0; b < num_blocks; b++) {
            suppressed[b] |= mask[i * num_blocks + b];
        }
    }
    return keep;
}

// ============================================================
// CPU baseline NMS
// ============================================================

std::vector<int> nmsCPU(std::vector<Box>& boxes, float threshold) {
    // Sort by score descending
    std::sort(boxes.begin(), boxes.end(),
              [](const Box& a, const Box& b) { return a.score > b.score; });

    std::vector<bool> suppressed(boxes.size(), false);
    std::vector<int> keep;

    for (size_t i = 0; i < boxes.size(); i++) {
        if (suppressed[i]) continue;
        keep.push_back(i);
        for (size_t j = i + 1; j < boxes.size(); j++) {
            if (suppressed[j]) continue;
            float xx1 = std::max(boxes[i].x1, boxes[j].x1);
            float yy1 = std::max(boxes[i].y1, boxes[j].y1);
            float xx2 = std::min(boxes[i].x2, boxes[j].x2);
            float yy2 = std::min(boxes[i].y2, boxes[j].y2);
            float w = std::max(0.0f, xx2 - xx1);
            float h = std::max(0.0f, yy2 - yy1);
            float inter = w * h;
            float area_a = (boxes[i].x2-boxes[i].x1)*(boxes[i].y2-boxes[i].y1);
            float area_b = (boxes[j].x2-boxes[j].x1)*(boxes[j].y2-boxes[j].y1);
            float iou = inter / (area_a + area_b - inter + 1e-6f);
            if (iou > threshold) suppressed[j] = true;
        }
    }
    return keep;
}

// ============================================================
// Main
// ============================================================

int main() {
    int n = 2000;  // Typical: YOLOv8 after confidence filtering
    float threshold = 0.45f;

    printf("NMS Benchmark\n");
    printf("  Detections: %d\n", n);
    printf("  IoU threshold: %.2f\n", threshold);
    printf("==========================================\n");
    printDeviceInfo();
    printf("==========================================\n\n");

    // Generate random boxes (sorted by score)
    std::vector<Box> boxes(n);
    srand(42);
    for (int i = 0; i < n; i++) {
        float cx = (rand() % 640);
        float cy = (rand() % 640);
        float w = 20 + (rand() % 200);
        float h = 20 + (rand() % 200);
        boxes[i] = {cx - w/2, cy - h/2, cx + w/2, cy + h/2,
                     1.0f - (float)i/n, 0};
    }

    // Flatten boxes for GPU
    std::vector<float> flat_boxes(n * 4);
    for (int i = 0; i < n; i++) {
        flat_boxes[i*4+0] = boxes[i].x1;
        flat_boxes[i*4+1] = boxes[i].y1;
        flat_boxes[i*4+2] = boxes[i].x2;
        flat_boxes[i*4+3] = boxes[i].y2;
    }

    // --- CPU Baseline ---
    auto cpu_start = std::chrono::high_resolution_clock::now();
    int cpu_runs = 100;
    int cpu_kept = 0;
    for (int r = 0; r < cpu_runs; r++) {
        auto temp = boxes;
        auto keep = nmsCPU(temp, threshold);
        cpu_kept = keep.size();
    }
    auto cpu_end = std::chrono::high_resolution_clock::now();
    float cpu_ms = std::chrono::duration<float, std::milli>(
        cpu_end - cpu_start).count() / cpu_runs;
    printf("CPU NMS:                 %8.3f ms (%d kept)\n", cpu_ms, cpu_kept);

    // --- GPU Setup ---
    float *d_boxes;
    CUDA_CHECK(cudaMalloc(&d_boxes, n * 4 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_boxes, flat_boxes.data(),
                          n * 4 * sizeof(float), cudaMemcpyHostToDevice));

    // --- V2: Parallel bitmask NMS ---
    int num_blocks = (n + NMS_BLOCK_SIZE - 1) / NMS_BLOCK_SIZE;
    unsigned long long *d_mask;
    CUDA_CHECK(cudaMalloc(&d_mask, n * num_blocks * sizeof(unsigned long long)));

    dim3 grid_nms(num_blocks, num_blocks);
    dim3 block_nms(NMS_BLOCK_SIZE);

    auto launch_v2 = [&]() {
        CUDA_CHECK(cudaMemset(d_mask, 0,
                              n * num_blocks * sizeof(unsigned long long)));
        nmsParallelKernel<<<grid_nms, block_nms>>>(
            d_boxes, n, threshold, d_mask);
    };

    float v2_ms = benchmarkKernel(launch_v2);

    // Get results
    std::vector<unsigned long long> h_mask(n * num_blocks);
    CUDA_CHECK(cudaMemcpy(h_mask.data(), d_mask,
                          n * num_blocks * sizeof(unsigned long long),
                          cudaMemcpyDeviceToHost));
    auto gpu_keep = nmsWithBitmasks(h_mask.data(), nullptr, n, num_blocks);

    printf("GPU Parallel NMS:        %8.3f ms (%d kept)\n",
           v2_ms, (int)gpu_keep.size());

    printf("\n--- Summary ---\n");
    printf("CPU → GPU speedup: %.1fx\n", cpu_ms / v2_ms);

    CUDA_CHECK(cudaFree(d_boxes));
    CUDA_CHECK(cudaFree(d_mask));

    return 0;
}
