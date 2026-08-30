#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include "row_max.cuh"

torch::Tensor row_max(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.scalar_type() == torch::kHalf, "input must be fp16");
    TORCH_CHECK(input.dim() == 2, "input must be 2D [rows, cols]");
    input = input.contiguous();

    auto output = torch::empty({input.size(0)}, input.options());
    kernova::row_max_launch(static_cast<const __half*>(input.data_ptr()),
                            static_cast<__half*>(output.data_ptr()),
                            static_cast<size_t>(input.size(0)), static_cast<size_t>(input.size(1)),
                            at::cuda::getCurrentCUDAStream());
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("row_max", &row_max, "Row-wise max (CUDA), input: [rows, cols] fp16");
}
