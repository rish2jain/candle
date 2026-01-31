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
template <
    typename T,
    typename U,
    typename IR = T,
    int W = work_per_thread<T>()
>
[[kernel]] void cast_kernel(
    constant size_t &dim,
    device const T* input,
    device U* output,
    uint tid [[thread_position_in_grid]]
) {
    const uint step = div_ceil<W>(dim);
    #pragma clang loop unroll(full)
    for (uint i = tid; i < dim; i += step) {
        output[i] = static_cast<U>(static_cast<IR>(input[i]));
    }
}

template <typename T, typename U, typename IR = T>
[[kernel]] void cast_kernel_strided(
    constant size_t &dim,
    constant size_t &num_dims,
    constant size_t *dims,
    constant size_t *strides,
    constant const T *input,
    device U *output,
    uint tid [[ thread_position_in_grid ]]
) {
    if (tid >= dim) return;
    output[tid] = static_cast<U>(
        static_cast<IR>(input[get_strided_index(tid, num_dims, dims, strides)])
    );
}

// Macros to help initialize kernels
#define init_kernel(name, func, ...) \
  template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;

#define init_cast(tname, t, uname, u)                                           \
    init_kernel("cast_" #tname "_" #uname, cast_kernel, t, u)                   \
    init_kernel("cast_" #tname "_" #uname "_strided", cast_kernel_strided, t, u)

#if defined(__HAVE_BFLOAT__)
#define init_cast_all(tname, t)         \
    init_cast(tname, t, f32, float)     \
    init_cast(tname, t, f16, half)      \
    init_cast(tname, t, bf16, bfloat)   \
    init_cast(tname, t, i64, int64_t)   \
    init_cast(tname, t, u32, uint32_t)  \
    init_cast(tname, t, u8, uint8_t)
#else
#define init_cast_all(tname, t)         \
    init_cast(tname, t, f32, float)     \
    init_cast(tname, t, f16, half)      \
    init_cast(tname, t, i64, int64_t)   \
    init_cast(tname, t, u32, uint32_t)  \
    init_cast(tname, t, u8, uint8_t)
#endif


init_cast_all(f32, float);
init_cast_all(f16, half);
#if defined(__HAVE_BFLOAT__)
init_cast_all(bf16, bfloat);
#endif
init_cast_all(i64, int64_t);
init_cast_all(u32, uint32_t);
init_cast_all(u8, uint8_t);
