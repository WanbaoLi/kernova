cmake_minimum_required(VERSION 3.24)
project(kernova LANGUAGES CUDA CXX)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# src/ 下每个 .cu 都会编进这个库：未来的 C++ 推理框架直接链接 libkernova_core.a。
# 公共头文件在 include/ 下（#include "rmsnorm.cuh"）。
# 现阶段主要用来验证 kernel 能独立通过 nvcc 编译（正确性由 Python 对照测试保证）。
# CUDA_ARCHITECTURES=native 会自动探测当前 GPU（RTX 5060 = sm_120）。
file(GLOB KERNEL_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/*.cu)
add_library(kernova_core STATIC ${KERNEL_SOURCES})
target_include_directories(kernova_core PUBLIC ${CMAKE_SOURCE_DIR}/include)
set_target_properties(kernova_core PROPERTIES CUDA_ARCHITECTURES native)
