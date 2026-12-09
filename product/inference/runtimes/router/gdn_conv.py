"""One CUDA kernel for the Gated DeltaNet short convolution: conv + SiLU + split, in place of five ops.

Transformers' fallback path for Qwen3.5's linear-attention layers does, per layer:
transpose-copy (B,T,C)->(B,C,T), depthwise conv1d (PyTorch's generic kernel), slice, SiLU on a
strided view, transpose back, then a reshape copy for each of q, k and v. Every step reads and
writes the whole (B, T, 6144) activation.

This kernel reads the projection output once in its natural (B, T, C) layout and writes q, k and v
as three contiguous tensors, ready for the delta-rule kernel. Each thread owns 8 channels (one
16-byte load) and walks a strip of tokens, keeping the last three rows in registers, so every
input row is read from memory once.

It reproduces PyTorch's arithmetic step by step, to give bit-identical output:
- the conv accumulates in fp32 from 0, taps in kernel order, skipping taps before the sequence
  start (PyTorch's conv_depthwise2d_forward_kernel_generic does the same, with FMA contraction);
- the conv result is rounded to bf16 (the conv's output dtype) before SiLU;
- SiLU is x / (1 + exp(-x)) in fp32 with IEEE division and accurate expf (PyTorch's silu kernel),
  rounded to bf16 (round to nearest even).

Compiled at runtime with NVRTC and launched through the CUDA driver API (cuda-bindings), both
already in the router's pinned environment, so no package is added.
"""

import ctypes
import functools
import os

SOURCE = r"""
__device__ __forceinline__ float bf16_to_float(unsigned short bits) {
    return __uint_as_float(((unsigned int)bits) << 16);
}

// The same instruction PyTorch's CUDA bf16 conversion compiles to on sm_80+ (__float2bfloat16):
// round to nearest even, canonical NaN.
__device__ __forceinline__ unsigned short float_to_bf16(float value) {
    unsigned short bits;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return bits;
}

__device__ __forceinline__ void load8(const unsigned short* source, float* out) {
    uint4 raw = *reinterpret_cast<const uint4*>(source);
    unsigned int words[4] = {raw.x, raw.y, raw.z, raw.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[2 * i] = bf16_to_float((unsigned short)(words[i] & 0xffffu));
        out[2 * i + 1] = bf16_to_float((unsigned short)(words[i] >> 16));
    }
}

extern "C" __global__ void conv_silu_split(
    const unsigned short* __restrict__ x,  // [batch * T, C] bf16
    const unsigned short* __restrict__ w,  // [C, 4] bf16
    unsigned short* __restrict__ q,        // [batch * T, key_dim]
    unsigned short* __restrict__ k,        // [batch * T, key_dim]
    unsigned short* __restrict__ v,        // [batch * T, value_dim]
    int T, int C, int key_dim, int value_dim, int tokens_per_thread)
{
    const int group = blockIdx.x * blockDim.x + threadIdx.x;
    if (group >= C / 8) return;
    const int c0 = group * 8;
    const int t_start = blockIdx.y * tokens_per_thread;
    if (t_start >= T) return;
    const int t_end = min(t_start + tokens_per_thread, T);
    const long long row0 = (long long)blockIdx.z * T;

    float weight[8][4];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int tap = 0; tap < 4; ++tap) weight[i][tap] = bf16_to_float(w[(c0 + i) * 4 + tap]);
    }

    unsigned short* out;
    int out_dim, oc;
    if (c0 < key_dim) { out = q; out_dim = key_dim; oc = c0; }
    else if (c0 < 2 * key_dim) { out = k; out_dim = key_dim; oc = c0 - key_dim; }
    else { out = v; out_dim = value_dim; oc = c0 - 2 * key_dim; }

    float window[3][8];  // rows t-3, t-2, t-1
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        const int t = t_start - 3 + r;
        if (t >= 0) {
            load8(x + (row0 + t) * C + c0, window[r]);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) window[r][i] = 0.0f;
        }
    }

    for (int t = t_start; t < t_end; ++t) {
        float current[8];
        load8(x + (row0 + t) * C + c0, current);
        unsigned short result[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float acc = 0.0f;
            if (t - 3 >= 0) acc += weight[i][0] * window[0][i];
            if (t - 2 >= 0) acc += weight[i][1] * window[1][i];
            if (t - 1 >= 0) acc += weight[i][2] * window[2][i];
            acc += weight[i][3] * current[i];
            const float y = bf16_to_float(float_to_bf16(acc));
            result[i] = float_to_bf16(y / (1.0f + expf(-y)));
        }
        uint4 packed;
        packed.x = (unsigned int)result[0] | ((unsigned int)result[1] << 16);
        packed.y = (unsigned int)result[2] | ((unsigned int)result[3] << 16);
        packed.z = (unsigned int)result[4] | ((unsigned int)result[5] << 16);
        packed.w = (unsigned int)result[6] | ((unsigned int)result[7] << 16);
        *reinterpret_cast<uint4*>(out + (row0 + t) * out_dim + oc) = packed;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            window[0][i] = window[1][i];
            window[1][i] = window[2][i];
            window[2][i] = current[i];
        }
    }
}

// v2: same arithmetic, but each step loads UNROLL rows at once (independent 16-byte loads in
// flight), then computes and stores them. More memory-level parallelism for HBM3e.
#define UNROLL 4
extern "C" __global__ void conv_silu_split_v2(
    const unsigned short* __restrict__ x, const unsigned short* __restrict__ w,
    unsigned short* __restrict__ q, unsigned short* __restrict__ k, unsigned short* __restrict__ v,
    int T, int C, int key_dim, int value_dim, int tokens_per_thread)
{
    const int group = blockIdx.x * blockDim.x + threadIdx.x;
    if (group >= C / 8) return;
    const int c0 = group * 8;
    const int t_start = blockIdx.y * tokens_per_thread;
    if (t_start >= T) return;
    const int t_end = min(t_start + tokens_per_thread, T);
    const long long row0 = (long long)blockIdx.z * T;

    float weight[8][4];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int tap = 0; tap < 4; ++tap) weight[i][tap] = bf16_to_float(w[(c0 + i) * 4 + tap]);
    }
    unsigned short* out;
    int out_dim, oc;
    if (c0 < key_dim) { out = q; out_dim = key_dim; oc = c0; }
    else if (c0 < 2 * key_dim) { out = k; out_dim = key_dim; oc = c0 - key_dim; }
    else { out = v; out_dim = value_dim; oc = c0 - 2 * key_dim; }

    // rows[0..2] = t-3..t-1, rows[3..3+UNROLL-1] = the rows being produced this step
    float rows[3 + UNROLL][8];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        const int t = t_start - 3 + r;
        if (t >= 0) load8(x + (row0 + t) * C + c0, rows[r]);
        else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) rows[r][i] = 0.0f;
        }
    }
    for (int t = t_start; t < t_end; t += UNROLL) {
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            if (t + u < t_end) load8(x + (row0 + t + u) * C + c0, rows[3 + u]);
        }
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int tt = t + u;
            if (tt >= t_end) break;
            unsigned short result[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float acc = 0.0f;
                if (tt - 3 >= 0) acc += weight[i][0] * rows[u][i];
                if (tt - 2 >= 0) acc += weight[i][1] * rows[u + 1][i];
                if (tt - 1 >= 0) acc += weight[i][2] * rows[u + 2][i];
                acc += weight[i][3] * rows[u + 3][i];
                const float y = bf16_to_float(float_to_bf16(acc));
                result[i] = float_to_bf16(y / (1.0f + expf(-y)));
            }
            uint4 packed;
            packed.x = (unsigned int)result[0] | ((unsigned int)result[1] << 16);
            packed.y = (unsigned int)result[2] | ((unsigned int)result[3] << 16);
            packed.z = (unsigned int)result[4] | ((unsigned int)result[5] << 16);
            packed.w = (unsigned int)result[6] | ((unsigned int)result[7] << 16);
            *reinterpret_cast<uint4*>(out + (row0 + tt) * out_dim + oc) = packed;
        }
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) rows[r][i] = rows[UNROLL + r][i];
        }
    }
}

// v3: a block owns TILE_T output tokens x TILE_C channels. All TILE_T + 3 input rows of the tile
// are copied global -> shared with cp.async (no registers, every copy in flight at once), so a
// block keeps ~35 KB of loads outstanding instead of 16 bytes per thread. Same arithmetic.
#define TILE_T 32
#define TILE_C 512
__device__ __forceinline__ void cp_async16(void* shared_dst, const void* global_src, int src_bytes) {
    const unsigned int dst = (unsigned int)__cvta_generic_to_shared(shared_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(global_src), "r"(src_bytes));
}

// MODE 0: PyTorch's formula (accurate expf, IEEE division).
// MODE 1: hardware approximations (__expf, __fdividef): cheaper, exactness not guaranteed.
// MODE 2: approximations where they were verified to round to the same bf16 as MODE 0 for every
//         bf16 input (|y| <= HYBRID_LIMIT), MODE 0 elsewhere.
#define HYBRID_LIMIT 64.0f
template <int MODE>
__device__ __forceinline__ float silu(float y) {
    if (MODE == 1 || (MODE == 2 && fabsf(y) <= HYBRID_LIMIT)) return __fdividef(y, 1.0f + __expf(-y));
    return y / (1.0f + expf(-y));
}

template <int MODE>
__device__ __forceinline__ void conv_tile(
    const unsigned short* __restrict__ x, const unsigned short* __restrict__ w,
    unsigned short* __restrict__ q, unsigned short* __restrict__ k, unsigned short* __restrict__ v,
    int T, int C, int key_dim, int value_dim)
{
    __shared__ __align__(16) unsigned short tile[TILE_T + 3][TILE_C];
    const int groups = TILE_C / 8;
    const int c_base = blockIdx.x * TILE_C;
    const int t0 = blockIdx.y * TILE_T;
    const long long row0 = (long long)blockIdx.z * T;

    for (int index = threadIdx.x; index < (TILE_T + 3) * groups; index += blockDim.x) {
        const int r = index / groups;
        const int g = index - r * groups;
        const int t = t0 - 3 + r;
        const bool inside = t >= 0 && t < T;
        const unsigned short* source = inside ? x + (row0 + t) * C + c_base + g * 8 : x;
        cp_async16(&tile[r][g * 8], source, inside ? 16 : 0);  // 0 bytes read => zero fill
    }
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();

    const int g = threadIdx.x % groups;
    const int lane = threadIdx.x / groups;
    const int c0 = c_base + g * 8;
    float weight[8][4];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int tap = 0; tap < 4; ++tap) weight[i][tap] = bf16_to_float(w[(c0 + i) * 4 + tap]);
    }
    unsigned short* out;
    int out_dim, oc;
    if (c0 < key_dim) { out = q; out_dim = key_dim; oc = c0; }
    else if (c0 < 2 * key_dim) { out = k; out_dim = key_dim; oc = c0 - key_dim; }
    else { out = v; out_dim = value_dim; oc = c0 - 2 * key_dim; }

    for (int j = lane; j < TILE_T; j += 256 / groups) {
        const int t = t0 + j;
        if (t >= T) break;
        float rows[4][8];  // tile rows j..j+3 = input rows t-3..t
        #pragma unroll
        for (int r = 0; r < 4; ++r) load8(&tile[j + r][g * 8], rows[r]);
        unsigned short result[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float acc = 0.0f;
            if (t - 3 >= 0) acc += weight[i][0] * rows[0][i];
            if (t - 2 >= 0) acc += weight[i][1] * rows[1][i];
            if (t - 1 >= 0) acc += weight[i][2] * rows[2][i];
            acc += weight[i][3] * rows[3][i];
            const float y = bf16_to_float(float_to_bf16(acc));
            if (MODE == 3) {
                // Fast path; exact path only when some lane of the warp is outside the verified
                // range (never, for real activations), so no lane pays for both. The warp shares
                // one token (TILE_C / 8 = 64 >= 32 threads per token row), so the vote is uniform.
                const bool outside = !(fabsf(y) <= HYBRID_LIMIT);
                float value = __fdividef(y, 1.0f + __expf(-y));
                if (__any_sync(0xffffffffu, outside)) {
                    if (outside) value = y / (1.0f + expf(-y));
                }
                result[i] = float_to_bf16(value);
            } else {
                result[i] = float_to_bf16(silu<MODE>(y));
            }
        }
        uint4 packed;
        packed.x = (unsigned int)result[0] | ((unsigned int)result[1] << 16);
        packed.y = (unsigned int)result[2] | ((unsigned int)result[3] << 16);
        packed.z = (unsigned int)result[4] | ((unsigned int)result[5] << 16);
        packed.w = (unsigned int)result[6] | ((unsigned int)result[7] << 16);
        *reinterpret_cast<uint4*>(out + (row0 + t) * out_dim + oc) = packed;
    }
}

extern "C" __global__ void __launch_bounds__(256) conv_silu_split_v3(
    const unsigned short* __restrict__ x, const unsigned short* __restrict__ w,
    unsigned short* __restrict__ q, unsigned short* __restrict__ k, unsigned short* __restrict__ v,
    int T, int C, int key_dim, int value_dim, int unused)
{
    conv_tile<0>(x, w, q, k, v, T, C, key_dim, value_dim);
}

extern "C" __global__ void __launch_bounds__(256) conv_silu_split_v3_fast(
    const unsigned short* __restrict__ x, const unsigned short* __restrict__ w,
    unsigned short* __restrict__ q, unsigned short* __restrict__ k, unsigned short* __restrict__ v,
    int T, int C, int key_dim, int value_dim, int unused)
{
    conv_tile<1>(x, w, q, k, v, T, C, key_dim, value_dim);
}

extern "C" __global__ void __launch_bounds__(256) conv_silu_split_v3_hybrid(
    const unsigned short* __restrict__ x, const unsigned short* __restrict__ w,
    unsigned short* __restrict__ q, unsigned short* __restrict__ k, unsigned short* __restrict__ v,
    int T, int C, int key_dim, int value_dim, int unused)
{
    conv_tile<2>(x, w, q, k, v, T, C, key_dim, value_dim);
}

extern "C" __global__ void __launch_bounds__(256) conv_silu_split_v4(
    const unsigned short* __restrict__ x, const unsigned short* __restrict__ w,
    unsigned short* __restrict__ q, unsigned short* __restrict__ k, unsigned short* __restrict__ v,
    int T, int C, int key_dim, int value_dim, int unused)
{
    conv_tile<3>(x, w, q, k, v, T, C, key_dim, value_dim);
}
"""

THREADS = 256


def _check(result, what):
    from cuda.bindings import driver, nvrtc

    status = result[0]
    ok = status in (driver.CUresult.CUDA_SUCCESS, nvrtc.nvrtcResult.NVRTC_SUCCESS)
    if not ok:
        raise RuntimeError(f"{what} failed: {status}")
    return result[1] if len(result) == 2 else result[1:]


@functools.cache
def _kernel(device_index: int, major: int, minor: int, name: bytes = b"conv_silu_split"):
    """Compiled once per device (a module belongs to the device's primary context)."""
    from cuda.bindings import driver, nvrtc

    program = _check(nvrtc.nvrtcCreateProgram(SOURCE.encode(), b"gdn_conv.cu", 0, [], []), "nvrtcCreateProgram")
    options = [f"--gpu-architecture=sm_{major}{minor}".encode(), b"--std=c++17"]
    (status,) = nvrtc.nvrtcCompileProgram(program, len(options), options)
    if status != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        size = _check(nvrtc.nvrtcGetProgramLogSize(program), "nvrtcGetProgramLogSize")
        log = b" " * size
        nvrtc.nvrtcGetProgramLog(program, log)
        raise RuntimeError(f"NVRTC compile failed: {log.decode(errors='replace')}")
    size = _check(nvrtc.nvrtcGetCUBINSize(program), "nvrtcGetCUBINSize")
    cubin = b" " * size
    _check((nvrtc.nvrtcGetCUBIN(program, cubin)[0], None), "nvrtcGetCUBIN")
    module = _check(driver.cuModuleLoadData(cubin), "cuModuleLoadData")
    return module, _check(driver.cuModuleGetFunction(module, name), "cuModuleGetFunction")


KERNELS = {"v1": (b"conv_silu_split", 528), "v2": (b"conv_silu_split_v2", 2112), "v3": (b"conv_silu_split_v3", None),
           "v3fast": (b"conv_silu_split_v3_fast", None), "v3hybrid": (b"conv_silu_split_v3_hybrid", None),
           "v4": (b"conv_silu_split_v4", None)}
TILE_T, TILE_C = 32, 512  # v3's tile; must match the CUDA source
DEFAULT_KERNEL = os.environ.get("GDN_CONV_KERNEL", "v3")


def conv_silu_split(mixed_qkv, weight, key_dim: int, value_dim: int, kernel: str = DEFAULT_KERNEL):
    """mixed_qkv: (B, T, C) bf16 contiguous; weight: (C, 1, 4) bf16. Returns q, k, v as (B, T, dim)."""
    import torch
    from cuda.bindings import driver

    batch, length, channels = mixed_qkv.shape
    if mixed_qkv.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or weight.shape[-1] != 4:
        raise ValueError("expects bf16 inputs and a width-4 conv")
    if not mixed_qkv.is_cuda or weight.device != mixed_qkv.device:
        raise ValueError("inputs must be on the same CUDA device")
    if channels != 2 * key_dim + value_dim or channels % 8 or key_dim % 8:
        raise ValueError("channel split must be multiples of 8 and sum to C")
    device = mixed_qkv.device
    q = torch.empty((batch, length, key_dim), dtype=torch.bfloat16, device=device)
    k = torch.empty_like(q)
    v = torch.empty((batch, length, value_dim), dtype=torch.bfloat16, device=device)
    if batch == 0 or length == 0:
        return q, k, v
    mixed_qkv = mixed_qkv.contiguous()
    if mixed_qkv.data_ptr() % 16:  # the kernel loads 16 bytes at a time
        mixed_qkv = mixed_qkv.clone()
    weight = weight.reshape(channels, 4).contiguous()

    tiled = kernel.startswith(("v3", "v4"))
    if tiled and (channels % TILE_C or key_dim % TILE_C):
        kernel, tiled = "v1", False  # a v3 tile must not straddle q, k and v
    name, target_blocks = KERNELS[kernel]
    index = device.index if device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(index):
        _, function = _kernel(index, *torch.cuda.get_device_capability(index), name)
    groups = channels // 8
    if tiled:
        tokens_per_thread = 0
        grid = (channels // TILE_C, (length + TILE_T - 1) // TILE_T, batch)
    else:
        tokens_per_thread = max(1, min(32, (batch * length * ((groups + THREADS - 1) // THREADS)) // target_blocks))
        grid = ((groups + THREADS - 1) // THREADS, (length + tokens_per_thread - 1) // tokens_per_thread, batch)
    arguments = (
        (mixed_qkv.data_ptr(), weight.data_ptr(), q.data_ptr(), k.data_ptr(), v.data_ptr(),
         length, channels, key_dim, value_dim, tokens_per_thread),
        (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
         ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int),
    )
    stream = driver.CUstream(torch.cuda.current_stream(mixed_qkv.device).cuda_stream)
    _check((driver.cuLaunchKernel(function, *grid, THREADS, 1, 1, 0, stream, arguments, 0)[0], None),
           "cuLaunchKernel")
    return q, k, v


def kernel_registers(kernel: str) -> int:
    """Registers per thread the compiled kernel uses (to reason about occupancy)."""
    import torch
    from cuda.bindings import driver

    index = torch.cuda.current_device()
    _, function = _kernel(index, *torch.cuda.get_device_capability(index), KERNELS[kernel][0])
    attribute = driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS
    return _check(driver.cuFuncGetAttribute(attribute, function), "cuFuncGetAttribute")


def reference_conv_silu_split(mixed_qkv, weight, key_dim: int, value_dim: int):
    """Transformers 5.23's own fallback sequence for the same result (for tests and A/B)."""
    import torch
    from transformers.models.qwen3_5.modeling_qwen3_5 import causal_conv1d_fn

    batch, length, _ = mixed_qkv.shape
    convolved = causal_conv1d_fn(mixed_qkv.transpose(1, 2), weight.squeeze(1), None, activation="silu")
    query, key, value = torch.split(convolved.transpose(1, 2), [key_dim, key_dim, value_dim], dim=-1)
    return (query.reshape(batch, length, key_dim), key.reshape(batch, length, key_dim),
            value.reshape(batch, length, value_dim))
