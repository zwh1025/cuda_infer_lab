#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>

void kv_pack_launch(
    const void* cache, const int64_t* ids, void* packed,
    int64_t C, int64_t L, int64_t N, int64_t B, int64_t H, int64_t D,
    int64_t elem_size, int64_t valid_last, int mode, int split_override,
    cudaStream_t stream
);
void kv_unpack_launch(
    const void* packed, const int64_t* ids, void* cache,
    int64_t C, int64_t L, int64_t N, int64_t B, int64_t H, int64_t D,
    int64_t elem_size, int mode, int split_override, cudaStream_t stream
);

void pack_cuda(
    torch::Tensor cache, torch::Tensor ids, torch::Tensor packed,
    int64_t valid_last, int64_t mode, int64_t split_override
) {
    TORCH_CHECK(cache.is_cuda(), "cache must be a CUDA tensor");
    TORCH_CHECK(ids.is_cuda(), "ids must be a CUDA tensor");
    TORCH_CHECK(packed.is_cuda(), "packed must be a CUDA tensor");
    TORCH_CHECK(cache.is_contiguous(), "cache must be contiguous");
    TORCH_CHECK(packed.is_contiguous(), "packed must be contiguous");
    TORCH_CHECK(ids.is_contiguous(), "ids must be contiguous");
    TORCH_CHECK(cache.dim() == 6 && cache.size(0) == 2, "cache shape [2,L,N,B,H,D]");
    TORCH_CHECK(ids.scalar_type() == torch::kInt64, "ids must be int64");
    TORCH_CHECK(cache.scalar_type() == packed.scalar_type(), "dtype mismatch");
    TORCH_CHECK(ids.device() == cache.device() && packed.device() == cache.device(),
                "device mismatch");
    const int64_t L = cache.size(1);
    const int64_t N = cache.size(2);
    const int64_t B = cache.size(3);
    const int64_t H = cache.size(4);
    const int64_t D = cache.size(5);
    const int64_t C = ids.numel();
    TORCH_CHECK(C == 0 || packed.size(0) == C, "packed C mismatch");
    TORCH_CHECK(valid_last >= 0 && valid_last <= B, "valid_last out of range");
    auto stream = at::cuda::getCurrentCUDAStream(cache.get_device()).stream();
    kv_pack_launch(
        cache.data_ptr(), ids.data_ptr<int64_t>(), packed.data_ptr(),
        C, L, N, B, H, D, cache.element_size(), valid_last,
        static_cast<int>(mode), static_cast<int>(split_override), stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void unpack_cuda(
    torch::Tensor packed, torch::Tensor ids, torch::Tensor cache,
    int64_t mode, int64_t split_override
) {
    TORCH_CHECK(cache.is_cuda(), "cache must be a CUDA tensor");
    TORCH_CHECK(ids.is_cuda(), "ids must be a CUDA tensor");
    TORCH_CHECK(packed.is_cuda(), "packed must be a CUDA tensor");
    TORCH_CHECK(cache.is_contiguous(), "cache must be contiguous");
    TORCH_CHECK(packed.is_contiguous(), "packed must be contiguous");
    TORCH_CHECK(ids.is_contiguous(), "ids must be contiguous");
    TORCH_CHECK(cache.dim() == 6 && cache.size(0) == 2, "cache shape [2,L,N,B,H,D]");
    TORCH_CHECK(ids.scalar_type() == torch::kInt64, "ids must be int64");
    TORCH_CHECK(cache.scalar_type() == packed.scalar_type(), "dtype mismatch");
    TORCH_CHECK(ids.device() == cache.device() && packed.device() == cache.device(),
                "device mismatch");
    const int64_t L = cache.size(1);
    const int64_t N = cache.size(2);
    const int64_t B = cache.size(3);
    const int64_t H = cache.size(4);
    const int64_t D = cache.size(5);
    const int64_t C = ids.numel();
    TORCH_CHECK(C == 0 || packed.size(0) == C, "packed C mismatch");
    auto stream = at::cuda::getCurrentCUDAStream(cache.get_device()).stream();
    kv_unpack_launch(
        packed.data_ptr(), ids.data_ptr<int64_t>(), cache.data_ptr(),
        C, L, N, B, H, D, cache.element_size(),
        static_cast<int>(mode), static_cast<int>(split_override), stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_cuda", &pack_cuda, "Paged KV pack (K0/K1/K3)",
          py::arg("cache"), py::arg("ids"), py::arg("packed"),
          py::arg("valid_last"), py::arg("mode") = 0,
          py::arg("split_override") = 0);
    m.def("unpack_cuda", &unpack_cuda, "Paged KV unpack (K0/K1/K3)",
          py::arg("packed"), py::arg("ids"), py::arg("cache"),
          py::arg("mode") = 0, py::arg("split_override") = 0);
}
