#include <metal_stdlib>
using namespace metal;

template<uint D>
METAL_FUNC uint get_strided_idx(
    uint idx,
    constant const size_t *shape,
    constant const size_t *strides
);

template<>
METAL_FUNC uint get_strided_idx<1>(
    uint idx,
    constant const size_t *shape,
    constant const size_t *strides
) {
    return (idx % shape[0]) * strides[0];
}

template<>
METAL_FUNC uint get_strided_idx<2>(
    uint idx,
    constant const size_t *shape,
    constant const size_t *strides
) {
    return (idx % shape[1]) * strides[1]
    + ((idx / shape[1]) % shape[0]) * strides[0];
}

template<>
METAL_FUNC uint get_strided_idx<3>(
    uint idx,
    constant const size_t *shape,
    constant const size_t *strides
) {
    return (idx % shape[2]) * strides[2]
    + ((idx / shape[2]) % shape[1]) * strides[1]
    + ((idx / shape[2] / shape[1]) % shape[0]) * strides[0];
}

template<>
METAL_FUNC uint get_strided_idx<4>(
    uint idx,
    constant const size_t *shape,
    constant const size_t *strides
) {
    return (idx % shape[3]) * strides[3]
    + ((idx / shape[3]) % shape[2]) * strides[2]
    + ((idx / shape[3] / shape[2]) % shape[1]) * strides[1]
    + ((idx / shape[3] / shape[2] / shape[1]) % shape[0]) * strides[0];
}

template<>
METAL_FUNC uint get_strided_idx<5>(
    uint idx,
    constant const size_t *shape,
    constant const size_t *strides
) {
    return (idx % shape[4]) * strides[4]
    + ((idx / shape[4]) % shape[3]) * strides[3]
    + ((idx / shape[4] / shape[3]) % shape[2]) * strides[2]
    + ((idx / shape[4] / shape[3] / shape[2]) % shape[1]) * strides[1]
    + ((idx / shape[4] / shape[3] / shape[2] / shape[1]) % shape[0]) * strides[0];
}

template<>
METAL_FUNC uint get_strided_idx<6>(
    uint idx,
    constant const size_t *shape,
    constant const size_t *strides
) {
    return (idx % shape[5]) * strides[5]
    + ((idx / shape[5]) % shape[4]) * strides[4]
    + ((idx / shape[5] / shape[4]) % shape[3]) * strides[3]
    + ((idx / shape[5] / shape[4] / shape[3]) % shape[2]) * strides[2]
    + ((idx / shape[5] / shape[4] / shape[3] / shape[2]) % shape[1]) * strides[1]
    + ((idx / shape[5] / shape[4] / shape[3] / shape[2] / shape[1]) % shape[0]) * strides[0];
}

METAL_FUNC uint get_strided_index(
    uint idx,
    constant const size_t &num_dims,
    constant const size_t *dims,
    constant const size_t *strides
) {
    switch (num_dims) {
        case 1: return get_strided_idx<1>(idx, dims, strides);
        case 2: return get_strided_idx<2>(idx, dims, strides);
        case 3: return get_strided_idx<3>(idx, dims, strides);
        case 4: return get_strided_idx<4>(idx, dims, strides);
        case 5: return get_strided_idx<5>(idx, dims, strides);
        case 6: return get_strided_idx<6>(idx, dims, strides);
        default: {
            uint strided_i = 0;
            #pragma clang loop unroll(full)
            for (uint d = 0; d < num_dims; d++) {
                uint dim_idx = num_dims - 1 - d;
                strided_i += (idx % dims[dim_idx]) * strides[dim_idx];
                idx /= dims[dim_idx];
            }
            return strided_i;
        }
    }
}

template<uint Y>
constexpr uint div_ceil(uint x) {
    return x / Y + (x % Y > 0);
}

template<uint X, uint Y>
constexpr uint div_ceil() {
    return X / Y + (X % Y > 0);
}

template<typename T>
constexpr uint work_per_thread() {
    return div_ceil<8, sizeof(T)>();
}

// Kernels
template <typename T, int W = work_per_thread<T>()>
[[kernel]] void affine_kernel(
    constant size_t &dim,
    constant float &mul,
    constant float &add,
    device const T *input,
    device T *output,
    uint tid [[thread_position_in_grid]]
) {
    const uint step = div_ceil<W>(dim);
    #pragma clang loop unroll(full)
    for (uint i = tid; i < dim; i += step) {
        output[i] = static_cast<T>(fma(float(input[i]), mul, add));
    }
}

template <typename T>
[[kernel]] void affine_kernel_strided(
    constant size_t &dim,
    constant size_t &num_dims,
    constant size_t *dims,
    constant size_t *strides,
    constant float &mul,
    constant float &add,
    constant const T *input,
    device T *output,
    uint tid [[ thread_position_in_grid ]]
) {
    if (tid >= dim) return;
    uint idx = get_strided_index(tid, num_dims, dims, strides);
    float result = fma(float(input[idx]), mul, add);
    output[tid] = static_cast<T>(result);
}

template <typename T, int W = work_per_thread<T>()>
[[kernel]] void powf_kernel(
    constant size_t &dim,
    constant float &mul,
    device const T *input,
    device T *output,
    uint tid [[thread_position_in_grid]]
) {
    const uint step = div_ceil<W>(dim);
    #pragma clang loop unroll(full)
    for (uint i = tid; i < dim; i += step) {
        output[i] = static_cast<T>(pow(static_cast<float>(input[i]), mul));
    }
}

template <typename T>
[[kernel]] void powf_kernel_strided(
    constant size_t &dim,
    constant size_t &num_dims,
    constant size_t *dims,
    constant size_t *strides,
    constant float &mul,
    constant const T *input,
    device T *output,
    uint tid [[ thread_position_in_grid ]]
) {
    if (tid >= dim) return;
    uint idx = get_strided_index(tid, num_dims, dims, strides);
    output[tid] = static_cast<T>(pow(static_cast<float>(input[idx]), mul));
}

template <typename T, int W = work_per_thread<T>()>
[[kernel]] void elu_kernel(
    constant size_t &dim,
    constant float &mul,
    device const T *input,
    device T *output,
    uint tid [[thread_position_in_grid]]
) {
    const uint step = div_ceil<W>(dim);
    #pragma clang loop unroll(full)
    for (uint i = tid; i < dim; i += step) {
        const T x = input[i];
        output[i] = static_cast<T>((x > 0) ? x : mul * (exp(x) - 1));
    }
}

template <typename T>
[[kernel]] void elu_kernel_strided(
    constant size_t &dim,
    constant size_t &num_dims,
    constant size_t *dims,
    constant size_t *strides,
    constant float &mul,
    constant const T *input,
    device T *output,
    uint tid [[ thread_position_in_grid ]]
) {
    if (tid >= dim) return;
    uint idx = get_strided_index(tid, num_dims, dims, strides);
    const T x = input[idx];
    output[tid] = static_cast<T>((x > 0) ? x : mul * (exp(x) - 1));
}

// Macros to help initialize kernels
#define init_kernel(name, func, ...) \
  template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;

#define init_affine(tname, t)                                           \
    init_kernel("affine_" #tname, affine_kernel, t)                     \
    init_kernel("affine_" #tname "_strided", affine_kernel_strided, t)

#define init_powf(tname, t)                                         \
    init_kernel("powf_" #tname, powf_kernel, t)                     \
    init_kernel("powf_" #tname "_strided", powf_kernel_strided, t)

#define init_elu(tname, t)                                          \
    init_kernel("elu_" #tname, elu_kernel, t)                       \
    init_kernel("elu_" #tname "_strided", elu_kernel_strided, t)


init_affine(u8, uint8_t);
init_affine(u32, uint32_t);
init_affine(i64, int64_t);
init_affine(f32, float);
init_affine(f16, half);

init_powf(f32, float);
init_powf(f16, half);

init_elu(f32, float);
init_elu(f16, half);

#if defined(__HAVE_BFLOAT__)
init_affine(bf16, bfloat);
init_powf(bf16, bfloat);
init_elu(bf16, bfloat);
#endif
