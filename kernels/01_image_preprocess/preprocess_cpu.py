#!/usr/bin/env python3
"""
CPU baseline for image preprocessing benchmark.
Resize + normalize + HWC→CHW using NumPy and OpenCV.
"""
import numpy as np
import cv2
import time

def preprocess_numpy(img, target_size=640):
    """Pure NumPy/OpenCV preprocessing."""
    resized = cv2.resize(img, (target_size, target_size),
                         interpolation=cv2.INTER_LINEAR)
    normalized = resized.astype(np.float32) / 255.0
    chw = normalized.transpose(2, 0, 1)  # HWC → CHW
    return np.ascontiguousarray(chw)

def benchmark(src_w=1280, src_h=720, target=640, runs=100):
    img = np.random.randint(0, 256, (src_h, src_w, 3), dtype=np.uint8)

    # Warmup
    for _ in range(10):
        preprocess_numpy(img, target)

    # Benchmark
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        preprocess_numpy(img, target)
        elapsed = (time.perf_counter() - start) * 1000  # ms
        times.append(elapsed)

    avg = np.mean(times)
    std = np.std(times)
    print(f"CPU Preprocessing Benchmark")
    print(f"  Input:  {src_w}x{src_h} → {target}x{target}")
    print(f"  Avg:    {avg:.3f} ms")
    print(f"  Std:    {std:.3f} ms")
    print(f"  Min:    {np.min(times):.3f} ms")
    print(f"  Max:    {np.max(times):.3f} ms")
    return avg

if __name__ == "__main__":
    benchmark()
