NVCC = nvcc
NVCC_FLAGS = -O3 -std=c++17 -Icommon
# Detect GPU architecture
# RTX 4070 Ti = sm_89 (Ada Lovelace)
# Jetson Orin = sm_87 (Ampere)
ARCH ?= sm_89

all: preprocess nms pointcloud histogram

preprocess:
	$(NVCC) $(NVCC_FLAGS) -arch=$(ARCH) \
		kernels/01_image_preprocess/preprocess.cu \
		-o build/preprocess

nms:
	$(NVCC) $(NVCC_FLAGS) -arch=$(ARCH) \
		kernels/02_nms/nms.cu \
		-o build/nms

pointcloud:
	$(NVCC) $(NVCC_FLAGS) -arch=$(ARCH) \
		kernels/03_pointcloud/downsample.cu \
		-o build/pointcloud

histogram:
	$(NVCC) $(NVCC_FLAGS) -arch=$(ARCH) \
		kernels/04_histogram/histogram.cu \
		-o build/histogram

# Build for Jetson Orin (sm_87)
jetson:
	$(MAKE) ARCH=sm_87

clean:
	rm -rf build/*

profile-nsys: preprocess
	nsys profile --stats=true -o profiling/nsight_systems/preprocess \
		./build/preprocess

profile-ncu: preprocess
	ncu --set full -o profiling/nsight_compute/preprocess \
		./build/preprocess

.PHONY: all clean jetson profile-nsys profile-ncu
