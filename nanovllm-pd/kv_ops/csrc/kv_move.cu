// Paged KV Pack / Unpack CUDA kernels (K0 scalar, K1 16-byte vectorized).
// Layout:
//   cache  [2, L, N, B, H, D]
//   ids    [C] int64
//   packed [C, 2, L, B, H, D]
// Each CTA handles one (j, kv, l) logical block.
#include <cuda_runtime.h>
#include <cstdint>

namespace {

__device__ __forceinline__ int64_t cta_coords(
    int64_t cta, int64_t L, int64_t C,
    int64_t& j, int64_t& kv, int64_t& l
) {
    const int64_t per_j = 2 * L;
    j = cta / per_j;
    int64_t rem = cta - j * per_j;
    kv = rem / L;
    l = rem - kv * L;
    return j;
}

__global__ void pack_k0_kernel(
    const uint8_t* __restrict__ cache,
    const int64_t* __restrict__ ids,
    uint8_t* __restrict__ packed,
    int64_t C, int64_t L, int64_t N, int64_t S,
    int64_t B, int64_t H, int64_t D, int64_t elem_size,
    int64_t valid_last
) {
    int64_t cta = static_cast<int64_t>(blockIdx.x);
    int64_t j, kv, l;
    cta_coords(cta, L, C, j, kv, l);
    if (j >= C) return;
    const int64_t S_bytes = S * elem_size;
    const int64_t tok_bytes = H * D * elem_size;
    const int64_t phys_block = (kv * L + l) * N + ids[j];
    const int64_t wire_block = (j * 2 + kv) * L + l;
    const uint8_t* src = cache + phys_block * S_bytes;
    uint8_t* dst = packed + wire_block * S_bytes;
    bool is_last = (j == C - 1) && (valid_last < B);
    int64_t copy_bytes = is_last ? valid_last * tok_bytes : S_bytes;
    if (copy_bytes < 0) copy_bytes = 0;
    if (copy_bytes > S_bytes) copy_bytes = S_bytes;
    for (int64_t i = threadIdx.x; i < copy_bytes; i += blockDim.x) {
        dst[i] = src[i];
    }
    if (is_last) {
        for (int64_t i = copy_bytes + threadIdx.x; i < S_bytes; i += blockDim.x) {
            dst[i] = 0;
        }
    }
}

__global__ void pack_k1_kernel(
    const uint8_t* __restrict__ cache,
    const int64_t* __restrict__ ids,
    uint8_t* __restrict__ packed,
    int64_t C, int64_t L, int64_t N, int64_t S,
    int64_t B, int64_t H, int64_t D, int64_t elem_size,
    int64_t valid_last
) {
    int64_t cta = static_cast<int64_t>(blockIdx.x);
    int64_t j, kv, l;
    cta_coords(cta, L, C, j, kv, l);
    if (j >= C) return;
    const int64_t S_bytes = S * elem_size;
    const int64_t tok_bytes = H * D * elem_size;
    const int64_t phys_block = (kv * L + l) * N + ids[j];
    const int64_t wire_block = (j * 2 + kv) * L + l;
    const uint8_t* src = cache + phys_block * S_bytes;
    uint8_t* dst = packed + wire_block * S_bytes;
    bool is_last = (j == C - 1) && (valid_last < B);
    int64_t copy_bytes = is_last ? valid_last * tok_bytes : S_bytes;
    if (copy_bytes < 0) copy_bytes = 0;
    if (copy_bytes > S_bytes) copy_bytes = S_bytes;

    const int64_t nvec = copy_bytes >> 4;
    const int4* src4 = reinterpret_cast<const int4*>(src);
    int4* dst4 = reinterpret_cast<int4*>(dst);
    for (int64_t i = threadIdx.x; i < nvec; i += blockDim.x) {
        dst4[i] = src4[i];
    }
    const int64_t tail_start = nvec << 4;
    for (int64_t i = tail_start + threadIdx.x; i < copy_bytes; i += blockDim.x) {
        dst[i] = src[i];
    }
    if (is_last) {
        for (int64_t i = copy_bytes + threadIdx.x; i < S_bytes; i += blockDim.x) {
            dst[i] = 0;
        }
    }
}

__global__ void unpack_k0_kernel(
    const uint8_t* __restrict__ packed,
    const int64_t* __restrict__ ids,
    uint8_t* __restrict__ cache,
    int64_t C, int64_t L, int64_t N, int64_t S,
    int64_t elem_size
) {
    int64_t cta = static_cast<int64_t>(blockIdx.x);
    int64_t j, kv, l;
    cta_coords(cta, L, C, j, kv, l);
    if (j >= C) return;
    const int64_t S_bytes = S * elem_size;
    const int64_t phys_block = (kv * L + l) * N + ids[j];
    const int64_t wire_block = (j * 2 + kv) * L + l;
    const uint8_t* src = packed + wire_block * S_bytes;
    uint8_t* dst = cache + phys_block * S_bytes;
    for (int64_t i = threadIdx.x; i < S_bytes; i += blockDim.x) {
        dst[i] = src[i];
    }
}

__global__ void unpack_k1_kernel(
    const uint8_t* __restrict__ packed,
    const int64_t* __restrict__ ids,
    uint8_t* __restrict__ cache,
    int64_t C, int64_t L, int64_t N, int64_t S,
    int64_t elem_size
) {
    int64_t cta = static_cast<int64_t>(blockIdx.x);
    int64_t j, kv, l;
    cta_coords(cta, L, C, j, kv, l);
    if (j >= C) return;
    const int64_t S_bytes = S * elem_size;
    const int64_t phys_block = (kv * L + l) * N + ids[j];
    const int64_t wire_block = (j * 2 + kv) * L + l;
    const uint8_t* src = packed + wire_block * S_bytes;
    uint8_t* dst = cache + phys_block * S_bytes;
    const int64_t nvec = S_bytes >> 4;
    const int4* src4 = reinterpret_cast<const int4*>(src);
    int4* dst4 = reinterpret_cast<int4*>(dst);
    for (int64_t i = threadIdx.x; i < nvec; i += blockDim.x) {
        dst4[i] = src4[i];
    }
    const int64_t tail_start = nvec << 4;
    for (int64_t i = tail_start + threadIdx.x; i < S_bytes; i += blockDim.x) {
        dst[i] = src[i];
    }
}

inline bool aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

__device__ __forceinline__ void copy_range(
    uint8_t* dst, const uint8_t* src, int64_t len, bool vec_ok
) {
    if (len <= 0) return;
    if (vec_ok) {
        const int4* src4 = reinterpret_cast<const int4*>(src);
        int4* dst4 = reinterpret_cast<int4*>(dst);
        const int64_t nvec = len >> 4;
        for (int64_t i = threadIdx.x; i < nvec; i += blockDim.x) {
            dst4[i] = src4[i];
        }
        const int64_t tail = nvec << 4;
        for (int64_t i = tail + threadIdx.x; i < len; i += blockDim.x) {
            dst[i] = src[i];
        }
    } else {
        for (int64_t i = threadIdx.x; i < len; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

__device__ __forceinline__ void zero_range(
    uint8_t* dst, int64_t len, bool vec_ok
) {
    if (len <= 0) return;
    if (vec_ok) {
        int4* dst4 = reinterpret_cast<int4*>(dst);
        const int4 z = make_int4(0, 0, 0, 0);
        const int64_t nvec = len >> 4;
        for (int64_t i = threadIdx.x; i < nvec; i += blockDim.x) {
            dst4[i] = z;
        }
        const int64_t tail = nvec << 4;
        for (int64_t i = tail + threadIdx.x; i < len; i += blockDim.x) {
            dst[i] = 0;
        }
    } else {
        for (int64_t i = threadIdx.x; i < len; i += blockDim.x) {
            dst[i] = 0;
        }
    }
}

__global__ void pack_k3_kernel(
    const uint8_t* __restrict__ cache,
    const int64_t* __restrict__ ids,
    uint8_t* __restrict__ packed,
    int64_t C, int64_t L, int64_t N, int64_t B,
    int64_t S_bytes, int64_t tok_bytes, int64_t elem_size,
    int64_t valid_last, int split, int vec_ok
) {
    const int64_t cta = static_cast<int64_t>(blockIdx.x);
    int64_t j, kv, l;
    cta_coords(cta, L, C, j, kv, l);
    if (j >= C) return;
    const int64_t s = static_cast<int64_t>(blockIdx.y);
    if (s >= split) return;
    const int64_t tok_begin = (B * s) / split;
    const int64_t tok_end = (B * (s + 1)) / split;
    if (tok_begin >= tok_end) return;

    const int64_t phys_block = (kv * L + l) * N + ids[j];
    const int64_t wire_block = (j * 2 + kv) * L + l;
    const uint8_t* src = cache + phys_block * S_bytes;
    uint8_t* dst = packed + wire_block * S_bytes;
    const int64_t byte_begin = tok_begin * tok_bytes;
    const int64_t byte_end = tok_end * tok_bytes;
    const bool is_last = (j == C - 1) && (valid_last < B);
    int64_t valid_end = byte_end;
    if (is_last) {
        int64_t ve = valid_last * tok_bytes;
        if (ve < valid_end) valid_end = ve;
    }
    const int64_t copy_end = valid_end > byte_begin ? valid_end : byte_begin;
    const bool aligned = vec_ok && ((byte_begin & 15) == 0);
    copy_range(dst + byte_begin, src + byte_begin,
               copy_end - byte_begin, aligned);
    if (byte_end > copy_end) {
        zero_range(dst + copy_end, byte_end - copy_end,
                   vec_ok && ((copy_end & 15) == 0));
    }
}

__global__ void unpack_k3_kernel(
    const uint8_t* __restrict__ packed,
    const int64_t* __restrict__ ids,
    uint8_t* __restrict__ cache,
    int64_t C, int64_t L, int64_t N, int64_t B,
    int64_t S_bytes, int64_t tok_bytes, int split, int vec_ok
) {
    const int64_t cta = static_cast<int64_t>(blockIdx.x);
    int64_t j, kv, l;
    cta_coords(cta, L, C, j, kv, l);
    if (j >= C) return;
    const int64_t s = static_cast<int64_t>(blockIdx.y);
    if (s >= split) return;
    const int64_t tok_begin = (B * s) / split;
    const int64_t tok_end = (B * (s + 1)) / split;
    if (tok_begin >= tok_end) return;
    const int64_t phys_block = (kv * L + l) * N + ids[j];
    const int64_t wire_block = (j * 2 + kv) * L + l;
    const uint8_t* src = packed + wire_block * S_bytes;
    uint8_t* dst = cache + phys_block * S_bytes;
    const int64_t byte_begin = tok_begin * tok_bytes;
    const int64_t byte_end = tok_end * tok_bytes;
    const bool aligned = vec_ok && ((byte_begin & 15) == 0);
    copy_range(dst + byte_begin, src + byte_begin,
               byte_end - byte_begin, aligned);
}

inline int select_mode(int mode, int64_t bytes_per_block, const void* a, const void* b) {
    bool vec_ok = (bytes_per_block % 16 == 0) && aligned16(a) && aligned16(b);
    if (mode == 1) return 0;                 // forced K0 scalar
    if (mode == 2) return vec_ok ? 1 : 0;    // forced K1 with scalar fallback
    if (mode == 3) return vec_ok ? 3 : 0;    // forced K3 with scalar fallback
    if (!vec_ok) return 0;                   // auto K2
    return 3;                                // auto prefers split-CTA K3
}

inline int choose_split(int64_t base_blocks, int64_t B, int split_override) {
    int max_s = static_cast<int>(B >= 2 ? B / 2 : 1);
    if (max_s > 32) max_s = 32;
    if (split_override > 0) {
        int s = static_cast<int>(split_override);
        return s < 1 ? 1 : (s > max_s ? max_s : s);
    }
    if (base_blocks <= 0) return 1;
    const int64_t target_ctas = 4096;
    int s = static_cast<int>((target_ctas + base_blocks - 1) / base_blocks);
    if (s < 1) s = 1;
    if (s > max_s) s = max_s;
    // Use the largest power-of-two split not exceeding the budget: keeps
    // equal token ranges and avoids tiny per-CTA tails (tuned on 4090 D).
    int p = 1;
    while (p * 2 <= s) p *= 2;
    return p;
}

}  // namespace

void kv_pack_launch(
    const void* cache, const int64_t* ids, void* packed,
    int64_t C, int64_t L, int64_t N, int64_t B, int64_t H, int64_t D,
    int64_t elem_size, int64_t valid_last, int mode, int split_override,
    cudaStream_t stream
) {
    if (C <= 0) return;
    const int64_t S = B * H * D;
    const int64_t S_bytes = S * elem_size;
    const int64_t tok_bytes = H * D * elem_size;
    int kernel = select_mode(mode, S_bytes, cache, packed);
    int64_t base_blocks = C * 2 * L;
    const int threads = 256;
    if (kernel == 3 && (tok_bytes % 16) != 0) kernel = 1;  // K3 vec path needs token alignment
    if (kernel == 3) {
        int split = choose_split(base_blocks, B, split_override);
        int vec_ok = ((tok_bytes % 16) == 0 && (S_bytes % 16) == 0 &&
                      aligned16(cache) && aligned16(packed)) ? 1 : 0;
        dim3 grid(static_cast<unsigned>(base_blocks),
                  static_cast<unsigned>(split));
        pack_k3_kernel<<<grid, threads, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(cache), ids,
            reinterpret_cast<uint8_t*>(packed),
            C, L, N, B, S_bytes, tok_bytes, elem_size,
            valid_last, split, vec_ok
        );
    } else if (kernel == 1) {
        int blocks = static_cast<int>(base_blocks);
        pack_k1_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(cache), ids,
            reinterpret_cast<uint8_t*>(packed),
            C, L, N, S, B, H, D, elem_size, valid_last
        );
    } else {
        int blocks = static_cast<int>(base_blocks);
        pack_k0_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(cache), ids,
            reinterpret_cast<uint8_t*>(packed),
            C, L, N, S, B, H, D, elem_size, valid_last
        );
    }
}

void kv_unpack_launch(
    const void* packed, const int64_t* ids, void* cache,
    int64_t C, int64_t L, int64_t N, int64_t B, int64_t H, int64_t D,
    int64_t elem_size, int mode, int split_override, cudaStream_t stream
) {
    if (C <= 0) return;
    const int64_t S = B * H * D;
    const int64_t S_bytes = S * elem_size;
    const int64_t tok_bytes = H * D * elem_size;
    int kernel = select_mode(mode, S_bytes, packed, cache);
    int64_t base_blocks = C * 2 * L;
    const int threads = 256;
    if (kernel == 3 && (tok_bytes % 16) != 0) kernel = 1;
    if (kernel == 3) {
        int split = choose_split(base_blocks, B, split_override);
        int vec_ok = ((tok_bytes % 16) == 0 && (S_bytes % 16) == 0 &&
                      aligned16(packed) && aligned16(cache)) ? 1 : 0;
        dim3 grid(static_cast<unsigned>(base_blocks),
                  static_cast<unsigned>(split));
        unpack_k3_kernel<<<grid, threads, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(packed), ids,
            reinterpret_cast<uint8_t*>(cache),
            C, L, N, B, S_bytes, tok_bytes, split, vec_ok
        );
    } else if (kernel == 1) {
        int blocks = static_cast<int>(base_blocks);
        unpack_k1_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(packed), ids,
            reinterpret_cast<uint8_t*>(cache),
            C, L, N, S, elem_size
        );
    } else {
        int blocks = static_cast<int>(base_blocks);
        unpack_k0_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(packed), ids,
            reinterpret_cast<uint8_t*>(cache),
            C, L, N, S, elem_size
        );
    }
}
