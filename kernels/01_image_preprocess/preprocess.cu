/*
 * Image Preprocessing CUDA Kernels for Edge AI Inference
 *
 * Resizes an image from camera resolution to model input size (640x640)
 * and normalizes pixel values from [0,255] to [0.0, 1.0] in CHW format.
 *
 * Three versions demonstrate progressive optimization:
 *   V1 (Naive):     Simple bilinear interpolation, one thread per output pixel
 *   V2 (Fused):     Fused resize + normalize + HWC→CHW in a single kernel
 *   V3 (Optimized): V2 + coalesced memory access pattern
 */

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <math.h>
#include "../../common/cuda_utils.cuh"
#include "../../common/timer.cuh"

// ============================================================
// V1: Naive — separate resize and normalize
// ============================================================

// Step 1: Resize using bilinear interpolation (HWC → HWC)
__global__ void resizeKernel_v1(
    const unsigned char* src, int src_w, int src_h,
    unsigned char* dst, int dst_w, int dst_h, int channels)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;  // output column
    int y = blockIdx.y * blockDim.y + threadIdx.y;  // output row

    if (x >= dst_w || y >= dst_h) return;

    // Map output pixel to input coordinates
    float scale_x = (float)src_w / dst_w;
    float scale_y = (float)src_h / dst_h;
    float src_x = (x + 0.5f) * scale_x - 0.5f;
    float src_y = (y + 0.5f) * scale_y - 0.5f;

    // Bilinear interpolation coordinates
    int x0 = (int)floorf(src_x);
    int y0 = (int)floorf(src_y);
    int x1 = min(x0 + 1, src_w - 1);
    int y1 = min(y0 + 1, src_h - 1);
    x0 = max(x0, 0);
    y0 = max(y0, 0);

    float fx = src_x - x0;
    float fy = src_y - y0;

    for (int c = 0; c < channels; c++) {
        float val = (1-fx)*(1-fy) * src[(y0*src_w + x0)*channels + c]
                  + fx*(1-fy)     * src[(y0*src_w + x1)*channels + c]
                  + (1-fx)*fy     * src[(y1*src_w + x0)*channels + c]
                  + fx*fy         * src[(y1*src_w + x1)*channels + c];
        dst[(y*dst_w + x)*channels + c] = (unsigned char)(val + 0.5f);
    }
}

// Step 2: Normalize [0,255] → [0,1] and convert HWC → CHW
__global__ void normalizeKernel_v1(
    const unsigned char* src, float* dst,
    int width, int height, int channels)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    for (int c = 0; c < channels; c++) {
        // HWC input: src[y * width * channels + x * channels + c]
        // CHW output: dst[c * height * width + y * width + x]
        unsigned char pixel = src[(y * width + x) * channels + c];
        dst[c * height * width + y * width + x] = pixel / 255.0f;
    }
}

// ============================================================
// V2: Fused — resize + normalize + HWC→CHW in one kernel
// ============================================================

__global__ void preprocessKernel_v2(
    const unsigned char* src, int src_w, int src_h,
    float* dst, int dst_w, int dst_h, int channels)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= dst_w || y >= dst_h) return;

    float scale_x = (float)src_w / dst_w;
    float scale_y = (float)src_h / dst_h;
    float src_x = (x + 0.5f) * scale_x - 0.5f;
    float src_y = (y + 0.5f) * scale_y - 0.5f;

    int x0 = (int)floorf(src_x);
    int y0 = (int)floorf(src_y);
    int x1 = min(x0 + 1, src_w - 1);
    int y1 = min(y0 + 1, src_h - 1);
    x0 = max(x0, 0);
    y0 = max(y0, 0);

    float fx = src_x - x0;
    float fy = src_y - y0;

    // Fused: interpolate, normalize, and write in CHW format
    for (int c = 0; c < channels; c++) {
        float val = (1-fx)*(1-fy) * src[(y0*src_w + x0)*channels + c]
                  + fx*(1-fy)     * src[(y0*src_w + x1)*channels + c]
                  + (1-fx)*fy     * src[(y1*src_w + x0)*channels + c]
                  + fx*fy         * src[(y1*src_w + x1)*channels + c];

        // Normalize and write directly in CHW layout
        dst[c * dst_h * dst_w + y * dst_w + x] = val / 255.0f;
    }
}

// ============================================================
// V3: Optimized — V2 + process all channels together for
//     better memory coalescing on the input side
// ============================================================

__global__ void preprocessKernel_v3(
    const unsigned char* __restrict__ src, int src_w, int src_h,
    float* __restrict__ dst, int dst_w, int dst_h)
{
    // Each thread processes one output pixel (all 3 channels)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = dst_w * dst_h;

    if (idx >= total) return;

    int x = idx % dst_w;
    int y = idx / dst_w;

    float scale_x = (float)src_w / dst_w;
    float scale_y = (float)src_h / dst_h;
    float src_x = (x + 0.5f) * scale_x - 0.5f;
    float src_y = (y + 0.5f) * scale_y - 0.5f;

    int x0 = (int)floorf(src_x);
    int y0 = (int)floorf(src_y);
    int x1 = min(x0 + 1, src_w - 1);
    int y1 = min(y0 + 1, src_h - 1);
    x0 = max(x0, 0);
    y0 = max(y0, 0);

    float fx = src_x - x0;
    float fy = src_y - y0;

    // Pre-compute weights
    float w00 = (1-fx)*(1-fy);
    float w10 = fx*(1-fy);
    float w01 = (1-fx)*fy;
    float w11 = fx*fy;

    // Load all 4 corner pixels for all channels at once
    // This groups memory reads together
    const unsigned char* p00 = &src[(y0*src_w + x0)*3];
    const unsigned char* p10 = &src[(y0*src_w + x1)*3];
    const unsigned char* p01 = &src[(y1*src_w + x0)*3];
    const unsigned char* p11 = &src[(y1*src_w + x1)*3];

    int plane = dst_w * dst_h;

    #pragma unroll
    for (int c = 0; c < 3; c++) {
        float val = w00 * p00[c] + w10 * p10[c]
                  + w01 * p01[c] + w11 * p11[c];
        dst[c * plane + y * dst_w + x] = val / 255.0f;
    }
}

// ============================================================
// Main: benchmark all versions
// ============================================================

int main(int argc, char** argv) {
    // Default: 1280x720 input → 640x640 output (typical edge AI pipeline)
    int src_w = 1280, src_h = 720;
    int dst_w = 640, dst_h = 640;
    int channels = 3;

    printf("Image Preprocessing Benchmark\n");
    printf("  Input:  %dx%d (%d channels)\n", src_w, src_h, channels);
    printf("  Output: %dx%d (CHW, float32, normalized)\n", dst_w, dst_h);
    printf("==========================================\n");
    printDeviceInfo();
    printf("==========================================\n\n");

    // Allocate host memory
    size_t src_size = src_w * src_h * channels * sizeof(unsigned char);
    size_t dst_uchar_size = dst_w * dst_h * channels * sizeof(unsigned char);
    size_t dst_float_size = dst_w * dst_h * channels * sizeof(float);

    unsigned char* h_src = (unsigned char*)malloc(src_size);
    float* h_dst = (float*)malloc(dst_float_size);

    // Fill with random pixel data
    srand(42);
    for (size_t i = 0; i < src_w * src_h * channels; i++)
        h_src[i] = rand() % 256;

    // Allocate device memory
    unsigned char *d_src, *d_resized;
    float *d_dst;
    CUDA_CHECK(cudaMalloc(&d_src, src_size));
    CUDA_CHECK(cudaMalloc(&d_resized, dst_uchar_size));
    CUDA_CHECK(cudaMalloc(&d_dst, dst_float_size));
    CUDA_CHECK(cudaMemcpy(d_src, h_src, src_size, cudaMemcpyHostToDevice));

    // ------- V1: Naive (two separate kernels) -------
    dim3 block2d(16, 16);
    dim3 grid_resize((dst_w + 15) / 16, (dst_h + 15) / 16);

    auto launch_v1 = [&]() {
        resizeKernel_v1<<<grid_resize, block2d>>>(
            d_src, src_w, src_h, d_resized, dst_w, dst_h, channels);
        normalizeKernel_v1<<<grid_resize, block2d>>>(
            d_resized, d_dst, dst_w, dst_h, channels);
    };

    float v1_ms = benchmarkKernel(launch_v1);
    printf("V1 (Naive, 2 kernels):   %8.3f ms\n", v1_ms);

    // ------- V2: Fused -------
    auto launch_v2 = [&]() {
        preprocessKernel_v2<<<grid_resize, block2d>>>(
            d_src, src_w, src_h, d_dst, dst_w, dst_h, channels);
    };

    float v2_ms = benchmarkKernel(launch_v2);
    printf("V2 (Fused):              %8.3f ms\n", v2_ms);

    // ------- V3: Optimized -------
    int total_pixels = dst_w * dst_h;
    int block1d = 256;
    int grid1d = (total_pixels + block1d - 1) / block1d;

    auto launch_v3 = [&]() {
        preprocessKernel_v3<<<grid1d, block1d>>>(
            d_src, src_w, src_h, d_dst, dst_w, dst_h);
    };

    float v3_ms = benchmarkKernel(launch_v3);
    printf("V3 (Optimized):          %8.3f ms\n", v3_ms);

    // ------- Summary -------
    printf("\n--- Summary ---\n");
    printf("V1 → V2 speedup: %.2fx (kernel fusion)\n", v1_ms / v2_ms);
    printf("V2 → V3 speedup: %.2fx (memory optimization)\n", v2_ms / v3_ms);
    printf("V1 → V3 speedup: %.2fx (total)\n", v1_ms / v3_ms);

    // Copy result back and verify (spot check)
    CUDA_CHECK(cudaMemcpy(h_dst, d_dst, dst_float_size, cudaMemcpyDeviceToHost));
    printf("\nVerification (first pixel, channel 0): %.4f (expected: 0.0-1.0)\n",
           h_dst[0]);

    // Cleanup
    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_resized));
    CUDA_CHECK(cudaFree(d_dst));
    free(h_src);
    free(h_dst);

    return 0;
}
