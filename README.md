# CUDA Kernel Benchmarks for Edge AI

Custom CUDA kernels solving real edge AI problems, with naive-to-optimized progression,
CPU baselines, Nsight profiling, and **cross-platform comparison between RTX 4070 Ti and Jetson Orin Nano**.

![Nsight Compute Profiling](profiling/nsight_compute/histogram_v1_summary.png)

## Key Finding

**The same optimization matters more on constrained hardware.**

Kernel fusion on the image preprocessing pipeline gave 1.82× speedup on a desktop GPU
but **3.16× on the Jetson Orin Nano** — because when you have 15× less memory bandwidth,
every wasted byte transfer counts.

## Performance Results

### GPU vs CPU Speedup

| Kernel | Operation | PC CPU → GPU | Jetson CPU → GPU |
|--------|-----------|-------------|-----------------|
| 1 | Image Preprocess (resize + normalize + HWC→CHW) | 269× | 56× |
| 2 | Non-Maximum Suppression (2000 detections) | 156× | 9.5× |
| 3 | Point Cloud Voxel Downsampling (100K points) | 10.7× | 7.9× |
| 4 | Image Histogram (1920×1080, shared memory) | 5.0× | 8.7× |

### Desktop GPU vs Edge GPU

| Kernel | RTX 4070 Ti (ms) | Jetson Orin Nano (ms) | Ratio |
|--------|-------------------|----------------------|-------|
| Image Preprocess V3 | 0.007 | 0.149 | 21× |
| NMS Parallel | 0.032 | 0.760 | 24× |
| Point Cloud Atomic | 0.627 | 5.744 | 9× |
| Histogram Shared | 0.083 | 0.194 | 2.3× |

The histogram gap is only 2.3× because shared memory is on-chip — its performance
doesn't depend on external memory bandwidth. The other kernels show 9–24× gaps,
closely tracking the bandwidth ratio (504 GB/s vs 32.6 GB/s = 15.5×).

### Optimization Impact: Desktop vs Edge

| Optimization | RTX 4070 Ti | Jetson Orin Nano |
|-------------|-------------|------------------|
| Preprocess: kernel fusion (V1→V3) | 1.82× | **3.16×** |
| Histogram: shared memory (V1→V2) | 6.1× | **6.5×** |

On bandwidth-constrained edge devices, optimization isn't a nice-to-have — it's the
difference between meeting your latency budget and missing it.

## The Four Kernels

### Kernel 1: Image Preprocessing

Every inference pipeline starts with resizing and normalizing camera frames.
Three versions show progressive optimization:

- **V1 (Naive):** Two separate kernels — resize, then normalize. Intermediate data
  makes a round-trip to global memory between kernels.
- **V2 (Fused):** Single kernel does resize + normalize + HWC→CHW. Intermediate values
  stay in registers, never touching global memory.
- **V3 (Optimized):** V2 + reorganized thread layout for better memory coalescing,
  pre-computed interpolation weights, and `#pragma unroll`.

Nsight Compute revealed 82% of memory accesses in V1 were wasted (uncoalesced reads
from scattered bilinear interpolation coordinates). Kernel fusion eliminated the
entire normalize kernel's memory traffic.

### Kernel 2: Non-Maximum Suppression (NMS)

After object detection, thousands of overlapping bounding boxes need to be reduced
to one box per object. NMS is algorithmically harder to parallelize because each
box's fate depends on other boxes.

- **CPU:** Sequential greedy suppression — O(n²) comparisons.
- **GPU (Parallel bitmask):** Compute all IoU pairs in parallel, store results as
  bitmasks, then apply sequential suppression on CPU using the bitmasks. This is
  the same approach used by Detectron2 and TensorRT.

156× speedup on desktop, 9.5× on Jetson — the lower edge speedup is because the
CPU-side bitmask suppression becomes the bottleneck on smaller GPUs.

### Kernel 3: Point Cloud Voxel Downsampling

LiDAR point clouds contain 100K+ points per scan. Voxel downsampling reduces density
by averaging points within grid cells — essential for real-time autonomous systems.

- **CPU:** Hash map accumulation — simple but single-threaded.
- **GPU (Atomic):** Hash points to voxels using `atomicAdd`. 10.7× speedup on desktop,
  but atomic contention limits parallelism when many points map to the same voxel.

This kernel demonstrates that **not every problem benefits equally from GPU parallelism**.
Atomic contention is the limiting factor — a sort-based approach (sort by voxel index,
then parallel reduce) would avoid atomics entirely at the cost of more complexity.

### Kernel 4: Image Histogram

The most instructive kernel in the collection. Computing a histogram of pixel
intensity values for exposure analysis.

- **V1 (Global atomic):** Every thread does `atomicAdd` to one of 256 bins in global
  memory. **Result: 0.8× — slower than CPU.** With 2 million pixels hitting 256 bins,
  the contention is catastrophic. Nsight Compute showed 0.59% compute throughput —
  99.4% of the GPU was idle, waiting in line.
- **V2 (Shared memory):** Each thread block accumulates into a private 256-bin histogram
  in fast shared memory (48KB on-chip), then writes to global memory once. **Result: 6.1×
  faster than V1, 5× faster than CPU.**

Nsight Compute confirmed: V1 compute throughput was 0.59%, V2 was 7.30% — a 12×
improvement in GPU utilization from one architectural change.

## Profiling with Nsight Tools

### Nsight Systems (Timeline View)

Nsight Systems revealed that memory transfers dominate the overall execution time.
For the preprocessing kernel:
- Host-to-Device transfer: 144 μs (2.765 MB input image)
- **Kernel execution: 7 μs** (V3 optimized)
- Device-to-Host transfer: 1,220 μs (4.915 MB output)

The D2H transfer takes **170× longer than the computation**. On Jetson, where CPU
and GPU share unified memory, these transfers can be nearly eliminated using
zero-copy access — a key advantage of edge devices with unified memory architecture.

### Nsight Compute (Kernel Analysis)

Nsight Compute provided actionable optimization guidance:

| Kernel | Top Issue | Est. Speedup | Root Cause |
|--------|-----------|-------------|------------|
| Preprocess V1 | Uncoalesced global accesses | 67% | Scattered bilinear reads |
| Preprocess V1 | L1TEX load inefficiency | 44% | Only 5.3/32 bytes used per sector |
| Histogram V1 | Drain stalls | 40% | 1126 cycles/warp waiting for atomics |
| Histogram V2 | Long scoreboard stalls | 91% | Shared memory bank conflicts |

## Quick Start

### Prerequisites

- NVIDIA GPU with CUDA support
- CUDA Toolkit 12.x
- Nsight Systems and Nsight Compute (for profiling)

### Build and Run
```bash
# Clone
git clone https://github.com/ciprianmanea/cuda-kernel-benchmarks.git
cd cuda-kernel-benchmarks
mkdir -p build

# Build for your GPU (check your compute capability)
# RTX 4070 Ti / RTX 40xx: sm_89
# Jetson Orin: sm_87
# RTX 3070 / RTX 30xx: sm_86
ARCH=sm_89  # Change to match your GPU

nvcc -O3 -std=c++17 -Icommon -arch=$ARCH kernels/01_image_preprocess/preprocess.cu -o build/preprocess
nvcc -O3 -std=c++17 -Icommon -arch=$ARCH kernels/02_nms/nms.cu -o build/nms
nvcc -O3 -std=c++17 -Icommon -arch=$ARCH kernels/03_pointcloud/downsample.cu -o build/pointcloud
nvcc -O3 -std=c++17 -Icommon -arch=$ARCH kernels/04_histogram/histogram.cu -o build/histogram

# Run all benchmarks
./build/preprocess
./build/nms
./build/pointcloud
./build/histogram

# CPU baseline
python3 -m venv venv && source venv/bin/activate
pip install numpy opencv-python
python3 kernels/01_image_preprocess/preprocess_cpu.py
```

### Profile
```bash
# Timeline view
nsys profile --stats=true -o profile_output ./build/preprocess

# Kernel deep-dive (may need sudo)
sudo $(which ncu) --set full -o profile_output ./build/histogram
```

## Project Structure
```
cuda-kernel-benchmarks/
├── kernels/
│   ├── 01_image_preprocess/
│   │   ├── preprocess.cu         # 3 versions: naive → fused → optimized
│   │   └── preprocess_cpu.py     # NumPy/OpenCV CPU baseline
│   ├── 02_nms/
│   │   └── nms.cu               # Parallel bitmask NMS + CPU baseline
│   ├── 03_pointcloud/
│   │   └── downsample.cu        # Atomic voxel downsampling + CPU baseline
│   └── 04_histogram/
│       └── histogram.cu         # Global atomic vs shared memory + CPU baseline
├── common/
│   ├── cuda_utils.cuh           # Error checking, device info
│   └── timer.cuh               # GPU timing utilities
├── profiling/
│   ├── nsight_systems/          # Timeline screenshots
│   └── nsight_compute/          # Kernel analysis screenshots
├── docs/
│   └── applicability.md         # How this transfers beyond CUDA
├── Makefile
├── README.md
└── LICENSE
```

## Hardware

| | Desktop | Edge |
|---|---------|------|
| **Device** | RTX 4070 Ti Super | Jetson Orin Nano Super |
| **Architecture** | Ada Lovelace (sm_89) | Ampere (sm_87) |
| **SMs** | 56 | 8 |
| **Memory** | 12 GB GDDR6X | 8 GB LPDDR5 (shared) |
| **Bandwidth** | 504 GB/s | 32.6 GB/s |
| **TDP** | 220W | 25W |
| **CUDA Toolkit** | 12.5 | 12.6 |

## Applicability Beyond CUDA

The optimization principles demonstrated here are not CUDA-specific:

- **Kernel/operation fusion** reduces memory traffic on any accelerator — Apple's Metal
  Performance Shaders, Intel's oneAPI, and Qualcomm's Hexagon DSP all benefit from
  combining operations.
- **Memory hierarchy awareness** (registers → shared/local → global → host) applies to
  every GPU and DSP architecture.
- **Profiling-driven optimization** is universal. OpenCL has its profilers, Metal has
  GPU Frame Capture, and every platform has tools equivalent to Nsight.
- **The insight that edge devices amplify optimization impact** applies whether you're
  targeting Jetson, Coral, Qualcomm RB5, or Apple Neural Engine.

The specific APIs change. The thinking doesn't.

## License

Apache 2.0 — see [LICENSE](LICENSE) for details.
