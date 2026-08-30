#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include "elementwise.cuh"

torch::Tensor add(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "tensors must be CUDA");
    TORCH_CHECK(a.scalar_type() == torch::kHalf && b.scalar_type() == torch::kHalf,
                "tensors must be fp16");
    TORCH_CHECK(a.numel() == b.numel(), "a and b must have the same numel");
    a = a.contiguous();
    b = b.contiguous();
    auto out = torch::empty_like(a);
    kernova::elementwise_add_launch(
        static_cast<const __half*>(a.data_ptr()), static_cast<const __half*>(b.data_ptr()),
        static_cast<__half*>(out.data_ptr()), static_cast<size_t>(a.numel()),
        at::cuda::getCurrentCUDAStream());
    return out;
}

torch::Tensor mul(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "tensors must be CUDA");
    TORCH_CHECK(a.scalar_type() == torch::kHalf && b.scalar_type() == torch::kHalf,
                "tensors must be fp16");
    TORCH_CHECK(a.numel() == b.numel(), "a and b must have the same numel");
    a = a.contiguous();
    b = b.contiguous();
    auto out = torch::empty_like(a);
    kernova::elementwise_mul_launch(
        static_cast<const __half*>(a.data_ptr()), static_cast<const __half*>(b.data_ptr()),
        static_cast<__half*>(out.data_ptr()), static_cast<size_t>(a.numel()),
        at::cuda::getCurrentCUDAStream());
    return out;
}

torch::Tensor silu(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kHalf, "x must be fp16 CUDA");
    x = x.contiguous();
    auto out = torch::empty_like(x);
    kernova::silu_launch(static_cast<const __half*>(x.data_ptr()),
                         static_cast<__half*>(out.data_ptr()), static_cast<size_t>(x.numel()),
                         at::cuda::getCurrentCUDAStream());
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("add", &add, "elementwise add (fp16)");
    m.def("mul", &mul, "elementwise mul (fp16)");
    m.def("silu", &silu, "SiLU activation (fp16)");
}
