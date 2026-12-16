# SPDX-License-Identifier: MIT
NVCC ?= nvcc
CUDA_ARCH_FLAGS ?= -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_86,code=compute_86
CXX ?= c++
.PHONY: all clean
all: cuda_wait
cuda_wait: cuda_wait.cu
	$(NVCC) -std=c++17 -O2 $(CUDA_ARCH_FLAGS) cuda_wait.cu -o cuda_wait
clean:
	rm -f cuda_wait vulkan_wait dependency.spv
GLSLC ?= glslc
all: vulkan_wait
dependency.spv: dependency.comp
	$(GLSLC) --target-env=vulkan1.2 -O dependency.comp -o dependency.spv
vulkan_wait: vulkan_wait.cpp dependency.spv
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Wno-missing-field-initializers vulkan_wait.cpp -lvulkan -o vulkan_wait
