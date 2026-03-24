# Applicability Beyond CUDA

## Core Principle

The four optimization patterns demonstrated in this project apply to every
parallel computing platform, not just NVIDIA CUDA:

### 1. Operation Fusion (Kernel 1)

Combining multiple operations into a single pass to avoid intermediate
memory writes is the single most impactful optimization in AI inference.
This is exactly what TensorRT, TVM, XLA, and every inference compiler does
automatically — understanding it at the kernel level means you can debug
why automated fusion sometimes fails and fix it manually.

Platform equivalents:
- TensorRT: automatic layer fusion during engine build
- Apple Core ML: operation merging in the ANE compiler
- Intel OpenVINO: subgraph fusion passes
- TVM/Apache TVM: operator fusion in the compilation schedule

### 2. Memory Hierarchy Optimization (Kernel 4)

Every processor has a memory hierarchy: registers (fast, tiny) → on-chip
cache/shared memory (fast, small) → main memory (slow, large). Using the
fast levels effectively is universally important.

Platform equivalents:
- OpenCL: local memory (equivalent to CUDA shared memory)
- Metal: threadgroup memory
- Hexagon DSP: L2 TCM (tightly coupled memory)

### 3. Parallelism Pattern Selection (Kernels 2 & 3)

Not every algorithm parallelizes equally well. NMS required a creative
bitmask approach. Point cloud downsampling hit atomic contention limits.
Choosing the right parallelism pattern for the problem is a skill that
transfers to any platform.

### 4. Profiling-Driven Development

The most important transferable skill is the methodology: profile first,
identify the bottleneck, optimize that specific bottleneck, measure again.
NVIDIA has Nsight. Apple has Instruments + GPU Frame Capture. Intel has
VTune. Qualcomm has Snapdragon Profiler. The tools differ; the discipline
is identical.

## The Edge Device Insight

The cross-platform comparison in this project (RTX 4070 Ti vs Jetson Orin
Nano) revealed that optimization impact amplifies on constrained hardware.
Kernel fusion gave 1.82× on desktop but 3.16× on edge — because the edge
device has 15× less memory bandwidth, making every wasted memory transaction
proportionally more costly.

This insight applies to every edge deployment: the optimization that seems
marginal on your development workstation may be critical on the target device.
Always benchmark on the actual deployment hardware.
