// RNS-NTT GPU implementation for polynomial-multiplication/negacyclic-batched@1.0.0.
//
// Computes c[b] = a[b] * b[b] mod (X^N + 1, q) for b = 0..B-1, where coefficients
// are L = ceil(W/32) little-endian u32 limbs and q is the largest prime < 2^W
// with q = 1 (mod 2N).
//
// Architecture:
//   - Dynamically selects K 31-bit NTT primes p_r < 2^31 (p_r = 1 mod 2N)
//     such that prod(p_r) > 4 * N * q^2.
//   - Processes the batch in chunks of B_CHUNK (up to 16) polynomials to keep
//     workspace memory bounded (~2 GB) and prime working sets L2-friendly.
//   - 2-step Cooley-Tukey / Gentleman-Sande negacyclic NTT (N = N1 * N2, N1,N2 <= 256)
//     with coalesced memory access along N2 (zero global transposes).
//   - Direct signed CRT reconstruction mod q using floating-point quotient
//     estimation (margin 0.25) and pseudo-Mersenne reduction mod q = 2^W - delta.
//   - Implements fherma_h2d / fherma_d2h for byte-for-byte host<->device transfers
//     outside fherma_run per the challenge rules.

#include "fherma.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <malloc.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr uint32_t MAX_B_CHUNK = 16;
constexpr uint32_t MAX_K = 128;
constexpr uint32_t MAX_L = 64;
constexpr uint32_t STEP1_TILE_C = 32;
constexpr uint32_t CRT_BLOCK = 32;
constexpr size_t STAGE_BYTES = 64ULL << 20;
constexpr uint32_t COPY_THREADS = 4;

void parallel_memcpy(void* dst, const void* src, size_t bytes) {
    if (bytes < (4ULL << 20)) {
        std::memcpy(dst, src, bytes);
        return;
    }
    std::thread workers[COPY_THREADS - 1];
    const size_t slice = (bytes + COPY_THREADS - 1) / COPY_THREADS;
    auto* d = static_cast<char*>(dst);
    const auto* s = static_cast<const char*>(src);
    for (uint32_t t = 0; t < COPY_THREADS - 1; ++t) {
        size_t off = static_cast<size_t>(t) * slice;
        size_t len = (off < bytes) ? std::min(slice, bytes - off) : 0;
        workers[t] = std::thread([d, s, off, len]() {
            if (len > 0) std::memcpy(d + off, s + off, len);
        });
    }
    size_t last_off = static_cast<size_t>(COPY_THREADS - 1) * slice;
    if (last_off < bytes) {
        std::memcpy(d + last_off, s + last_off, bytes - last_off);
    }
    for (auto& w : workers) w.join();
}

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

// ---------------------------------------------------------------------------
// Host modular arithmetic & prime / root generation
// ---------------------------------------------------------------------------

uint32_t mul_mod_u32(uint32_t a, uint32_t b, uint32_t p) {
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * b) % p);
}

uint32_t pow_mod_u32(uint32_t base, uint64_t exp, uint32_t p) {
    uint64_t res = 1;
    uint64_t b = base % p;
    while (exp > 0) {
        if (exp & 1) res = (res * b) % p;
        b = (b * b) % p;
        exp >>= 1;
    }
    return static_cast<uint32_t>(res);
}

bool is_prime_u32(uint32_t n) {
    if (n < 2) return false;
    static constexpr uint32_t small[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (uint32_t sp : small) {
        if (n == sp) return true;
        if (n % sp == 0) return false;
    }
    uint32_t d = n - 1;
    int s = 0;
    while ((d & 1) == 0) {
        d >>= 1;
        ++s;
    }
    static constexpr uint32_t bases[] = {2, 7, 61};
    for (uint32_t a : bases) {
        if (a % n == 0) continue;
        uint64_t x = pow_mod_u32(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool composite = true;
        for (int r = 1; r < s; ++r) {
            x = (x * x) % n;
            if (x == n - 1) {
                composite = false;
                break;
            }
        }
        if (composite) return false;
    }
    return true;
}

uint32_t find_primitive_2N_root(uint32_t p, uint32_t N) {
    uint64_t m = 2ULL * N;
    uint64_t e = (p - 1) / m;
    for (uint32_t g = 2; g < p; ++g) {
        uint32_t psi = pow_mod_u32(g, e, p);
        if (psi != 1 && pow_mod_u32(psi, N, p) == p - 1) {
            return psi;
        }
    }
    throw std::runtime_error("failed to find 2N-th root of unity");
}

// Multiply L-limb integer `acc` by `mul` mod q on host.
struct BigModQ {
    uint32_t L;
    uint32_t W;
    std::vector<uint32_t> q;
    uint32_t delta; // 2^W - q (when W > 32 and delta < 2^32)

    // Compare a (L limbs) >= b (L limbs)
    static bool geq(const uint32_t* a, const uint32_t* b, uint32_t L) {
        for (int i = static_cast<int>(L) - 1; i >= 0; --i) {
            if (a[i] != b[i]) return a[i] > b[i];
        }
        return true;
    }

    static void sub_inplace(uint32_t* a, const uint32_t* b, uint32_t L) {
        uint64_t borrow = 0;
        for (uint32_t i = 0; i < L; ++i) {
            uint64_t ai = a[i];
            uint64_t bi = static_cast<uint64_t>(b[i]) + borrow;
            if (ai >= bi) {
                a[i] = static_cast<uint32_t>(ai - bi);
                borrow = 0;
            } else {
                a[i] = static_cast<uint32_t>((1ULL << 32) + ai - bi);
                borrow = 1;
            }
        }
    }

    // Reduce (L+1)-limb number in place to < q (via repeated subtraction / delta).
    void reduce_inplace(std::vector<uint32_t>& x) const {
        if (x.size() < L + 1) x.resize(L + 1, 0);
        if (W <= 32) {
            uint64_t v = x[0] | (static_cast<uint64_t>(x[1]) << 32);
            x.assign(L, 0);
            x[0] = static_cast<uint32_t>(v % q[0]);
            return;
        }
        uint32_t w_mod = W % 32;
        uint32_t top_mask = (w_mod == 0) ? 0xFFFFFFFFu : ((1u << w_mod) - 1u);
        while (true) {
            uint64_t hi = 0;
            if (w_mod == 0) {
                hi = x[L];
                x[L] = 0;
            } else {
                hi = (x[L - 1] >> w_mod) | (static_cast<uint64_t>(x[L]) << (32 - w_mod));
                x[L - 1] &= top_mask;
                x[L] = 0;
            }
            if (hi == 0) break;
            // x += hi * delta (note hi < 2^32, delta < 2^32 => hi*delta < 2^64)
            uint64_t prod = hi * static_cast<uint64_t>(delta);
            uint64_t carry = prod & 0xFFFFFFFFULL;
            uint64_t s0 = static_cast<uint64_t>(x[0]) + carry;
            x[0] = static_cast<uint32_t>(s0);
            uint64_t c = (s0 >> 32) + (prod >> 32);
            for (uint32_t i = 1; i <= L && c > 0; ++i) {
                uint64_t si = static_cast<uint64_t>(x[i]) + (c & 0xFFFFFFFFULL);
                x[i] = static_cast<uint32_t>(si);
                c = (si >> 32) + (c >> 32);
            }
        }
        if (geq(x.data(), q.data(), L)) {
            sub_inplace(x.data(), q.data(), L);
        }
        x.resize(L);
    }

    std::vector<uint32_t> mul_u32_mod_q(const std::vector<uint32_t>& a, uint32_t m) const {
        std::vector<uint32_t> res(L + 1, 0);
        uint64_t carry = 0;
        for (uint32_t i = 0; i < L; ++i) {
            uint64_t p = static_cast<uint64_t>(a[i]) * m + carry;
            res[i] = static_cast<uint32_t>(p);
            carry = p >> 32;
        }
        res[L] = static_cast<uint32_t>(carry);
        reduce_inplace(res);
        return res;
    }
};

// ---------------------------------------------------------------------------
// Device modular arithmetic helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t d_add_mod(uint32_t a, uint32_t b, uint32_t p) {
    uint32_t s = a + b;
    return s >= p ? s - p : s;
}

__device__ __forceinline__ uint32_t d_sub_mod(uint32_t a, uint32_t b, uint32_t p) {
    return a >= b ? a - b : a + p - b;
}

__device__ __forceinline__ uint32_t d_shoup_mul(uint32_t a, uint32_t w, uint32_t w_shoup, uint32_t p) {
    uint32_t q = __umulhi(a, w_shoup);
    uint32_t r = a * w - q * p;
    return r >= p ? r - p : r;
}

__device__ __forceinline__ uint32_t d_barrett_u64(uint64_t x, uint32_t p, uint64_t mu64) {
    uint64_t q = __umul64hi(x, mu64);
    uint64_t r = x - q * static_cast<uint64_t>(p);
    return static_cast<uint32_t>(r >= p ? r - p : r);
}

__device__ __forceinline__ uint32_t d_mul_mod(uint32_t a, uint32_t b, uint32_t p, uint64_t mu64) {
    return d_barrett_u64(static_cast<uint64_t>(a) * b, p, mu64);
}

__device__ __forceinline__ uint32_t d_bitrev(uint32_t x, uint32_t log2_n) {
    return log2_n == 0 ? 0 : (__brev(x) >> (32 - log2_n));
}

// ---------------------------------------------------------------------------
// Device State & Constant Metadata
// ---------------------------------------------------------------------------

struct PrimeMeta {
    uint32_t p;
    uint64_t mu64;        // floor(2^64 / p)
    uint32_t pow2_32;     // 2^32 mod p
    uint32_t pow2_64;     // 2^64 mod p
    uint32_t inv_Mr;      // (M/p)^{-1} mod p
    uint32_t inv_Mr_shoup;
    double inv_p_double;  // 1.0 / (double)p
};

struct State {
    uint32_t B = 0;
    uint32_t N = 0;
    uint32_t W = 0;
    uint32_t L = 0;
    uint32_t N1 = 0;
    uint32_t N2 = 0;
    uint32_t log2_N1 = 0;
    uint32_t log2_N2 = 0;
    uint32_t K = 0;
    uint32_t delta = 0; // 2^W - q (for W > 32)
    uint32_t B_chunk = 0;

    // Host-side copy sizes
    size_t coeffs_elems = 0;

    // Device input/output buffers (kept in specification layout B x N x L x u32)
    uint32_t* d_a = nullptr;
    uint32_t* d_b = nullptr;
    uint32_t* d_c = nullptr;
    uint32_t* d_q = nullptr; // [L]

    // RNS workspace buffers for one chunk of B_chunk polynomials:
    // layout [K][B_chunk][N]
    uint32_t* d_buf0 = nullptr;
    uint32_t* d_buf1 = nullptr;
    uint32_t* d_buf2 = nullptr;
    uint32_t* d_buf3 = nullptr;

    // Per-prime metadata & precomputed tables
    PrimeMeta* d_primes = nullptr;    // [K]
    uint32_t* d_pow2_limbs = nullptr; // [K * L]: (2^{32*l}) mod p_r

    // Twiddles per prime:
    // Forward/Inverse length-N1: [K * N1]
    uint32_t* d_w1 = nullptr;
    uint32_t* d_w1_shoup = nullptr;
    uint32_t* d_w1_inv = nullptr;
    uint32_t* d_w1_inv_shoup = nullptr;
    // Forward/Inverse length-N2: [K * N2]
    uint32_t* d_w2 = nullptr;
    uint32_t* d_w2_shoup = nullptr;
    uint32_t* d_w2_inv = nullptr;
    uint32_t* d_w2_inv_shoup = nullptr;
    // Psi twists:
    // psi1[k, n1] = psi^{n1 * N2} mod p_k  [K * N1]
    // psi2[k, n2] = psi^{n2} mod p_k       [K * N2]
    // inv_psi1[k, n1] = N^{-1} * psi^{-n1 * N2} mod p_k  [K * N1]
    // inv_psi2[k, n2] = psi^{-n2} mod p_k                [K * N2]
    uint32_t* d_psi1 = nullptr;
    uint32_t* d_psi1_shoup = nullptr;
    uint32_t* d_psi2 = nullptr;
    uint32_t* d_psi2_shoup = nullptr;
    uint32_t* d_inv_psi1 = nullptr;
    uint32_t* d_inv_psi1_shoup = nullptr;
    uint32_t* d_inv_psi2 = nullptr;
    uint32_t* d_inv_psi2_shoup = nullptr;

    // Middle twiddles omega^{k1 * n2} and omega^{-k1 * n2}: [K * N]
    uint32_t* d_w_mid = nullptr;
    uint32_t* d_w_mid_shoup = nullptr;
    uint32_t* d_w_mid_inv = nullptr;
    uint32_t* d_w_mid_inv_shoup = nullptr;

    // CRT constants mod q:
    // d_Mr_q[r * L + l] = (M / p_r) mod q   [K * L]
    // d_M_q[l] = M mod q                     [L]
    uint32_t* d_Mr_q = nullptr;
    uint32_t* d_M_q = nullptr;

    // Pipelined pinned staging buffers for fast large H2D/D2H transfers
    void* h_stage[2] = {nullptr, nullptr};
    cudaStream_t copy_streams[2] = {nullptr, nullptr};
    bool use_staging = false;
};

// ---------------------------------------------------------------------------
// Kernel 1: Reduce wide-integer inputs (a, b) into K 31-bit RNS residues
// ---------------------------------------------------------------------------
// Grid: (num_coeff_tiles, B_cur) where each tile covers 32 coefficients
// Block: 256 threads
// Writes d_A_r[r * B_chunk * N + b_local * N + n] and d_B_r[...]
__global__ void reduce_all_primes_kernel(
    const uint32_t* __restrict__ d_a,
    const uint32_t* __restrict__ d_b,
    const PrimeMeta* __restrict__ primes,
    const uint32_t* __restrict__ pow2_limbs,
    uint32_t* __restrict__ d_A_r,
    uint32_t* __restrict__ d_B_r,
    uint32_t b_offset,
    uint32_t B_chunk,
    uint32_t N,
    uint32_t L,
    uint32_t K) {

    // Shared tile of 32 coefficients for a and b: [32 * MAX_L]
    __shared__ uint32_t smem_a[32 * MAX_L];
    __shared__ uint32_t smem_b[32 * MAX_L];

    const uint32_t b_local = blockIdx.y;
    const uint32_t b_global = b_offset + b_local;
    const uint32_t n_base = blockIdx.x * 32u;
    const uint32_t tile_n = min(32u, N - n_base);
    const uint32_t total_words = tile_n * L;

    const size_t poly_base = (static_cast<size_t>(b_global) * N + n_base) * L;
    for (uint32_t idx = threadIdx.x; idx < total_words; idx += blockDim.x) {
        smem_a[idx] = d_a[poly_base + idx];
        smem_b[idx] = d_b[poly_base + idx];
    }
    __syncthreads();

    const uint32_t total_pairs = tile_n * K;
    for (uint32_t pair = threadIdx.x; pair < total_pairs; pair += blockDim.x) {
        const uint32_t r = pair / tile_n;
        const uint32_t c = pair % tile_n;
        const PrimeMeta pm = primes[r];
        const uint32_t* p_pow = pow2_limbs + r * L;
        const uint32_t* ca = smem_a + c * L;
        const uint32_t* cb = smem_b + c * L;

        __uint128_t acc_a = 0;
        __uint128_t acc_b = 0;
        for (uint32_t l = 0; l < L; ++l) {
            const uint64_t pw = p_pow[l];
            acc_a += static_cast<uint64_t>(ca[l]) * pw;
            acc_b += static_cast<uint64_t>(cb[l]) * pw;
        }

        auto fold_reduce = [&](__uint128_t acc) -> uint32_t {
            uint64_t lo = static_cast<uint64_t>(acc);
            uint64_t hi = static_cast<uint64_t>(acc >> 64);
            uint64_t t1 = (lo & 0xFFFFFFFFULL) +
                          (lo >> 32) * static_cast<uint64_t>(pm.pow2_32) +
                          hi * static_cast<uint64_t>(pm.pow2_64);
            return d_barrett_u64(t1, pm.p, pm.mu64);
        };

        const size_t out_idx =
            (static_cast<size_t>(r) * B_chunk + b_local) * N + (n_base + c);
        d_A_r[out_idx] = fold_reduce(acc_a);
        d_B_r[out_idx] = fold_reduce(acc_b);
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Step 1 — Length-N1 negacyclic column NTTs + middle twiddles
// ---------------------------------------------------------------------------
// Grid: (num_col_tiles, B_cur, K)
// Block: (TILE_C, block_y) where TILE_C = min(32, N2), block_y = min(16, N1)
__global__ void ntt_step1_kernel(
    const uint32_t* __restrict__ d_A_r,
    const uint32_t* __restrict__ d_B_r,
    uint32_t* __restrict__ d_Y_a,
    uint32_t* __restrict__ d_Y_b,
    const PrimeMeta* __restrict__ primes,
    const uint32_t* __restrict__ d_w1,
    const uint32_t* __restrict__ d_w1_shoup,
    const uint32_t* __restrict__ d_psi1,
    const uint32_t* __restrict__ d_psi1_shoup,
    const uint32_t* __restrict__ d_psi2,
    const uint32_t* __restrict__ d_psi2_shoup,
    const uint32_t* __restrict__ d_w_mid,
    const uint32_t* __restrict__ d_w_mid_shoup,
    uint32_t B_chunk,
    uint32_t N,
    uint32_t N1,
    uint32_t N2,
    uint32_t log2_N1) {

    __shared__ uint32_t smem[256 * STEP1_TILE_C];

    const uint32_t r = blockIdx.z;
    const uint32_t b_local = blockIdx.y;
    const uint32_t tile_c = min(STEP1_TILE_C, N2);
    const uint32_t c0 = blockIdx.x * tile_c;
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t n2 = c0 + tx;

    const uint32_t p = primes[r].p;
    const uint32_t* w1 = d_w1 + r * N1;
    const uint32_t* w1_s = d_w1_shoup + r * N1;
    const uint32_t* psi1 = d_psi1 + r * N1;
    const uint32_t* psi1_s = d_psi1_shoup + r * N1;
    const uint32_t p2 = d_psi2[r * N2 + n2];
    const uint32_t p2_s = d_psi2_shoup[r * N2 + n2];
    const uint32_t* w_mid = d_w_mid + static_cast<size_t>(r) * N;
    const uint32_t* w_mid_s = d_w_mid_shoup + static_cast<size_t>(r) * N;

    const size_t base_off = (static_cast<size_t>(r) * B_chunk + b_local) * N;
    const uint32_t half_N1 = N1 >> 1;

    auto run_poly = [&](const uint32_t* __restrict__ in_ptr, uint32_t* __restrict__ out_ptr) {
        for (uint32_t n1 = ty; n1 < N1; n1 += blockDim.y) {
            uint32_t val = in_ptr[base_off + n1 * N2 + n2];
            val = d_shoup_mul(val, p2, p2_s, p);
            val = d_shoup_mul(val, psi1[n1], psi1_s[n1], p);
            smem[d_bitrev(n1, log2_N1) * tile_c + tx] = val;
        }
        __syncthreads();

        for (uint32_t half = 1; half < N1; half <<= 1) {
            const uint32_t len = half << 1;
            const uint32_t step = N1 / len;
            for (uint32_t bf = ty; bf < half_N1; bf += blockDim.y) {
                const uint32_t group = bf / half;
                const uint32_t j = bf % half;
                const uint32_t i0 = group * len + j;
                const uint32_t i1 = i0 + half;
                const uint32_t tw_idx = j * step;
                const uint32_t u = smem[i0 * tile_c + tx];
                const uint32_t v = d_shoup_mul(smem[i1 * tile_c + tx], w1[tw_idx], w1_s[tw_idx], p);
                smem[i0 * tile_c + tx] = d_add_mod(u, v, p);
                smem[i1 * tile_c + tx] = d_sub_mod(u, v, p);
            }
            __syncthreads();
        }

        for (uint32_t k1 = ty; k1 < N1; k1 += blockDim.y) {
            const uint32_t idx = k1 * N2 + n2;
            uint32_t val = smem[k1 * tile_c + tx];
            val = d_shoup_mul(val, w_mid[idx], w_mid_s[idx], p);
            out_ptr[base_off + idx] = val;
        }
    };

    run_poly(d_A_r, d_Y_a);
    __syncthreads();
    run_poly(d_B_r, d_Y_b);
}

// ---------------------------------------------------------------------------
// Kernel 3: Step 2 — Fused N2 Forward DIF + Pointwise Mul + N2 Inverse DIT
// ---------------------------------------------------------------------------
// Grid: (N1, B_cur, K)
// Block: max(1, N2 / 2) threads (<= 128)
__global__ void ntt_step2_fused_kernel(
    const uint32_t* __restrict__ d_Y_a,
    const uint32_t* __restrict__ d_Y_b,
    uint32_t* __restrict__ d_Z,
    const PrimeMeta* __restrict__ primes,
    const uint32_t* __restrict__ d_w2,
    const uint32_t* __restrict__ d_w2_shoup,
    const uint32_t* __restrict__ d_w2_inv,
    const uint32_t* __restrict__ d_w2_inv_shoup,
    uint32_t B_chunk,
    uint32_t N,
    uint32_t N2) {

    __shared__ uint32_t sa[256];
    __shared__ uint32_t sb[256];

    const uint32_t k1 = blockIdx.x;
    const uint32_t b_local = blockIdx.y;
    const uint32_t r = blockIdx.z;
    const uint32_t bf = threadIdx.x;
    const uint32_t half_N2 = N2 >> 1;

    const PrimeMeta pm = primes[r];
    const uint32_t p = pm.p;
    const uint32_t* w2 = d_w2 + r * N2;
    const uint32_t* w2_s = d_w2_shoup + r * N2;
    const uint32_t* w2_inv = d_w2_inv + r * N2;
    const uint32_t* w2_inv_s = d_w2_inv_shoup + r * N2;

    const size_t row_off = ((static_cast<size_t>(r) * B_chunk + b_local) * N) +
                           static_cast<size_t>(k1) * N2;

    sa[bf] = d_Y_a[row_off + bf];
    sa[bf + half_N2] = d_Y_a[row_off + bf + half_N2];
    sb[bf] = d_Y_b[row_off + bf];
    sb[bf + half_N2] = d_Y_b[row_off + bf + half_N2];
    __syncthreads();

    // Forward DIF NTT on sa and sb (normal -> bit-reversed)
    for (uint32_t half = half_N2; half >= 1; half >>= 1) {
        const uint32_t len = half << 1;
        const uint32_t step = N2 / len;
        const uint32_t group = bf / half;
        const uint32_t j = bf % half;
        const uint32_t i0 = group * len + j;
        const uint32_t i1 = i0 + half;
        const uint32_t tw_idx = j * step;
        const uint32_t tw = w2[tw_idx];
        const uint32_t tw_s = w2_s[tw_idx];

        const uint32_t ua = sa[i0];
        const uint32_t va = sa[i1];
        sa[i0] = d_add_mod(ua, va, p);
        sa[i1] = d_shoup_mul(d_sub_mod(ua, va, p), tw, tw_s, p);

        const uint32_t ub = sb[i0];
        const uint32_t vb = sb[i1];
        sb[i0] = d_add_mod(ub, vb, p);
        sb[i1] = d_shoup_mul(d_sub_mod(ub, vb, p), tw, tw_s, p);
        __syncthreads();
    }

    // Pointwise multiply in bit-reversed order
    sa[bf] = d_mul_mod(sa[bf], sb[bf], p, pm.mu64);
    sa[bf + half_N2] = d_mul_mod(sa[bf + half_N2], sb[bf + half_N2], p, pm.mu64);
    __syncthreads();

    // Inverse DIT NTT on sa (bit-reversed -> normal)
    for (uint32_t half = 1; half < N2; half <<= 1) {
        const uint32_t len = half << 1;
        const uint32_t step = N2 / len;
        const uint32_t group = bf / half;
        const uint32_t j = bf % half;
        const uint32_t i0 = group * len + j;
        const uint32_t i1 = i0 + half;
        const uint32_t tw_idx = j * step;

        const uint32_t u = sa[i0];
        const uint32_t v = d_shoup_mul(sa[i1], w2_inv[tw_idx], w2_inv_s[tw_idx], p);
        sa[i0] = d_add_mod(u, v, p);
        sa[i1] = d_sub_mod(u, v, p);
        __syncthreads();
    }

    d_Z[row_off + bf] = sa[bf];
    d_Z[row_off + bf + half_N2] = sa[bf + half_N2];
}

// ---------------------------------------------------------------------------
// Kernel 4: Step 3 — Inverse middle twiddles + N1 Inverse column NTT + N^{-1}*psi^{-n}
// ---------------------------------------------------------------------------
__global__ void ntt_step3_kernel(
    const uint32_t* __restrict__ d_Z,
    uint32_t* __restrict__ d_C_r,
    const PrimeMeta* __restrict__ primes,
    const uint32_t* __restrict__ d_w1_inv,
    const uint32_t* __restrict__ d_w1_inv_shoup,
    const uint32_t* __restrict__ d_inv_psi1,
    const uint32_t* __restrict__ d_inv_psi1_shoup,
    const uint32_t* __restrict__ d_inv_psi2,
    const uint32_t* __restrict__ d_inv_psi2_shoup,
    const uint32_t* __restrict__ d_w_mid_inv,
    const uint32_t* __restrict__ d_w_mid_inv_shoup,
    uint32_t B_chunk,
    uint32_t N,
    uint32_t N1,
    uint32_t N2,
    uint32_t log2_N1) {

    __shared__ uint32_t smem[256 * STEP1_TILE_C];

    const uint32_t r = blockIdx.z;
    const uint32_t b_local = blockIdx.y;
    const uint32_t tile_c = min(STEP1_TILE_C, N2);
    const uint32_t c0 = blockIdx.x * tile_c;
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t n2 = c0 + tx;

    const uint32_t p = primes[r].p;
    const uint32_t* w1_inv = d_w1_inv + r * N1;
    const uint32_t* w1_inv_s = d_w1_inv_shoup + r * N1;
    const uint32_t* inv_psi1 = d_inv_psi1 + r * N1;
    const uint32_t* inv_psi1_s = d_inv_psi1_shoup + r * N1;
    const uint32_t ip2 = d_inv_psi2[r * N2 + n2];
    const uint32_t ip2_s = d_inv_psi2_shoup[r * N2 + n2];
    const uint32_t* w_mid_inv = d_w_mid_inv + static_cast<size_t>(r) * N;
    const uint32_t* w_mid_inv_s = d_w_mid_inv_shoup + static_cast<size_t>(r) * N;

    const size_t base_off = (static_cast<size_t>(r) * B_chunk + b_local) * N;
    const uint32_t half_N1 = N1 >> 1;

    for (uint32_t k1 = ty; k1 < N1; k1 += blockDim.y) {
        const uint32_t idx = k1 * N2 + n2;
        uint32_t val = d_Z[base_off + idx];
        val = d_shoup_mul(val, w_mid_inv[idx], w_mid_inv_s[idx], p);
        smem[d_bitrev(k1, log2_N1) * tile_c + tx] = val;
    }
    __syncthreads();

    for (uint32_t half = 1; half < N1; half <<= 1) {
        const uint32_t len = half << 1;
        const uint32_t step = N1 / len;
        for (uint32_t bf = ty; bf < half_N1; bf += blockDim.y) {
            const uint32_t group = bf / half;
            const uint32_t j = bf % half;
            const uint32_t i0 = group * len + j;
            const uint32_t i1 = i0 + half;
            const uint32_t tw_idx = j * step;
            const uint32_t u = smem[i0 * tile_c + tx];
            const uint32_t v = d_shoup_mul(smem[i1 * tile_c + tx], w1_inv[tw_idx], w1_inv_s[tw_idx], p);
            smem[i0 * tile_c + tx] = d_add_mod(u, v, p);
            smem[i1 * tile_c + tx] = d_sub_mod(u, v, p);
        }
        __syncthreads();
    }

    for (uint32_t n1 = ty; n1 < N1; n1 += blockDim.y) {
        uint32_t val = smem[n1 * tile_c + tx];
        val = d_shoup_mul(val, ip2, ip2_s, p);
        val = d_shoup_mul(val, inv_psi1[n1], inv_psi1_s[n1], p);
        d_C_r[base_off + n1 * N2 + n2] = val;
    }
}

// ---------------------------------------------------------------------------
// Kernel 5: Exact signed CRT reconstruction + reduction mod q = 2^W - delta
// ---------------------------------------------------------------------------
// Grid: (ceil(N / CRT_BLOCK), B_cur)
// Block: CRT_BLOCK (32 threads)
__global__ void crt_reconstruct_kernel(
    const uint32_t* __restrict__ d_C_r,
    const PrimeMeta* __restrict__ primes,
    const uint32_t* __restrict__ d_Mr_q,
    const uint32_t* __restrict__ d_M_q,
    const uint32_t* __restrict__ d_q,
    uint32_t* __restrict__ d_c,
    uint32_t b_offset,
    uint32_t B_chunk,
    uint32_t N,
    uint32_t W,
    uint32_t L,
    uint32_t K,
    uint32_t delta) {

    __shared__ uint32_t smem_y[MAX_K * CRT_BLOCK];
    __shared__ uint32_t smem_z[(MAX_L + 3) * CRT_BLOCK];

    const uint32_t tx = threadIdx.x;
    const uint32_t b_local = blockIdx.y;
    const uint32_t b_global = b_offset + b_local;
    const uint32_t n = blockIdx.x * CRT_BLOCK + tx;
    const bool active = (n < N);

    // Pass 1: compute y_r = (c_r * inv_Mr) mod p_r and double sum S = sum(y_r / p_r)
    double S = 0.0;
    if (active) {
        for (uint32_t r = 0; r < K; ++r) {
            const PrimeMeta pm = primes[r];
            const size_t idx = (static_cast<size_t>(r) * B_chunk + b_local) * N + n;
            const uint32_t c_r = d_C_r[idx];
            const uint32_t y_r = d_shoup_mul(c_r, pm.inv_Mr, pm.inv_Mr_shoup, pm.p);
            smem_y[r * CRT_BLOCK + tx] = y_r;
            S += static_cast<double>(y_r) * pm.inv_p_double;
        }
    }

    if (active) {
        const uint32_t k_signed = static_cast<uint32_t>(llround(S));

        // Pass 2a: P = sum_r y_r * (M_r mod q) + K * q  (L + 2 limbs, strictly >= 0)
        uint64_t carry = 0;
        for (uint32_t l = 0; l < L; ++l) {
            __uint128_t acc = carry;
            acc += static_cast<uint64_t>(K) * d_q[l];
            for (uint32_t r = 0; r < K; ++r) {
                acc += static_cast<uint64_t>(smem_y[r * CRT_BLOCK + tx]) *
                       static_cast<uint64_t>(d_Mr_q[r * L + l]);
            }
            smem_z[l * CRT_BLOCK + tx] = static_cast<uint32_t>(acc);
            carry = static_cast<uint64_t>(acc >> 32);
        }
        smem_z[L * CRT_BLOCK + tx] = static_cast<uint32_t>(carry);
        smem_z[(L + 1) * CRT_BLOCK + tx] = static_cast<uint32_t>(carry >> 32);
        smem_z[(L + 2) * CRT_BLOCK + tx] = 0;

        // Pass 2b: subtract k_signed * (M mod q) (guaranteed P >= k_signed * M_q)
        uint64_t borrow = 0;
        for (uint32_t l = 0; l < L; ++l) {
            const uint64_t sub_val = static_cast<uint64_t>(k_signed) * d_M_q[l] + borrow;
            const uint32_t zi = smem_z[l * CRT_BLOCK + tx];
            const uint32_t sub_lo = static_cast<uint32_t>(sub_val);
            uint64_t next_borrow = sub_val >> 32;
            if (zi >= sub_lo) {
                smem_z[l * CRT_BLOCK + tx] = zi - sub_lo;
            } else {
                smem_z[l * CRT_BLOCK + tx] = static_cast<uint32_t>((1ULL << 32) + zi - sub_lo);
                next_borrow += 1;
            }
            borrow = next_borrow;
        }
        for (uint32_t l = L; l < L + 3 && borrow > 0; ++l) {
            const uint32_t zi = smem_z[l * CRT_BLOCK + tx];
            const uint32_t sub_lo = static_cast<uint32_t>(borrow);
            uint64_t next_borrow = borrow >> 32;
            if (zi >= sub_lo) {
                smem_z[l * CRT_BLOCK + tx] = zi - sub_lo;
            } else {
                smem_z[l * CRT_BLOCK + tx] = static_cast<uint32_t>((1ULL << 32) + zi - sub_lo);
                next_borrow += 1;
            }
            borrow = next_borrow;
        }

        // Pass 3: reduce smem_z mod q
        const size_t out_base = (static_cast<size_t>(b_global) * N + n) * L;
        if (W <= 32) {
            __uint128_t val =
                static_cast<__uint128_t>(smem_z[0 * CRT_BLOCK + tx]) |
                (static_cast<__uint128_t>(smem_z[1 * CRT_BLOCK + tx]) << 32) |
                (static_cast<__uint128_t>(smem_z[2 * CRT_BLOCK + tx]) << 64);
            d_c[out_base] = static_cast<uint32_t>(val % d_q[0]);
        } else {
            const uint32_t w_mod = W % 32;
            const uint32_t top_mask = (w_mod == 0) ? 0xFFFFFFFFu : ((1u << w_mod) - 1u);
            const uint32_t delta32 = delta;

            while (true) {
                // Extract Z_hi (up to 3 limbs) above bit W and clear those bits in Z_lo
                uint32_t hi0 = 0, hi1 = 0, hi2 = 0;
                const uint32_t zL0 = smem_z[L * CRT_BLOCK + tx];
                const uint32_t zL1 = smem_z[(L + 1) * CRT_BLOCK + tx];
                const uint32_t zL2 = smem_z[(L + 2) * CRT_BLOCK + tx];
                if (w_mod == 0) {
                    hi0 = zL0;
                    hi1 = zL1;
                    hi2 = zL2;
                } else {
                    const uint32_t zTop = smem_z[(L - 1) * CRT_BLOCK + tx];
                    hi0 = (zTop >> w_mod) | (zL0 << (32 - w_mod));
                    hi1 = (zL0 >> w_mod) | (zL1 << (32 - w_mod));
                    hi2 = (zL1 >> w_mod) | (zL2 << (32 - w_mod));
                    smem_z[(L - 1) * CRT_BLOCK + tx] = zTop & top_mask;
                }
                smem_z[L * CRT_BLOCK + tx] = 0;
                smem_z[(L + 1) * CRT_BLOCK + tx] = 0;
                smem_z[(L + 2) * CRT_BLOCK + tx] = 0;

                if ((hi0 | hi1 | hi2) == 0) break;

                // Add (hi0 + hi1*2^32 + hi2*2^64) * delta into smem_z[0..L+2]
                const uint64_t p0 = static_cast<uint64_t>(hi0) * delta32;
                const uint64_t p1 = static_cast<uint64_t>(hi1) * delta32 + (p0 >> 32);
                const uint64_t p2 = static_cast<uint64_t>(hi2) * delta32 + (p1 >> 32);

                const uint32_t add_w[4] = {
                    static_cast<uint32_t>(p0),
                    static_cast<uint32_t>(p1),
                    static_cast<uint32_t>(p2),
                    static_cast<uint32_t>(p2 >> 32)
                };
                uint64_t c = 0;
                for (uint32_t l = 0; l < L + 3; ++l) {
                    const uint64_t aw = (l < 4) ? add_w[l] : 0ULL;
                    if (l >= 4 && c == 0) break;
                    const uint64_t sum = static_cast<uint64_t>(smem_z[l * CRT_BLOCK + tx]) + aw + c;
                    smem_z[l * CRT_BLOCK + tx] = static_cast<uint32_t>(sum);
                    c = sum >> 32;
                }
            }

            // Now z < 2^W < 2*q; subtract q if z >= q
            bool geq = true;
            for (int l = static_cast<int>(L) - 1; l >= 0; --l) {
                const uint32_t zl = smem_z[l * CRT_BLOCK + tx];
                const uint32_t ql = d_q[l];
                if (zl != ql) {
                    geq = (zl > ql);
                    break;
                }
            }
            if (geq) {
                uint64_t borrow = 0;
                for (uint32_t l = 0; l < L; ++l) {
                    const uint64_t zi = smem_z[l * CRT_BLOCK + tx];
                    const uint64_t qi = static_cast<uint64_t>(d_q[l]) + borrow;
                    if (zi >= qi) {
                        smem_z[l * CRT_BLOCK + tx] = static_cast<uint32_t>(zi - qi);
                        borrow = 0;
                    } else {
                        smem_z[l * CRT_BLOCK + tx] = static_cast<uint32_t>((1ULL << 32) + zi - qi);
                        borrow = 1;
                    }
                }
            }
            for (uint32_t l = 0; l < L; ++l) {
                d_c[out_base + l] = smem_z[l * CRT_BLOCK + tx];
            }
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// FHERMA Entry Points
// ---------------------------------------------------------------------------

void* fherma_init(const fherma::Point& p) {
    if (p.N < 4 || (p.N & (p.N - 1)) != 0 || p.N > 65536) {
        throw std::runtime_error("N must be a power of two in [4, 65536]; got N=" +
                                 std::to_string(p.N));
    }
    if (p.L == 0 || p.L > MAX_L) {
        throw std::runtime_error("L out of supported range [1, 64]; got L=" +
                                 std::to_string(p.L));
    }
    if (p.B == 0) {
        throw std::runtime_error("B must be >= 1");
    }

    auto* s = new State{};
    s->B = p.B;
    s->N = p.N;
    s->W = p.W;
    s->L = p.L;

    uint32_t log2_N = 0;
    while ((1u << log2_N) < p.N) ++log2_N;
    s->log2_N1 = log2_N / 2;
    s->log2_N2 = log2_N - s->log2_N1;
    s->N1 = 1u << s->log2_N1;
    s->N2 = 1u << s->log2_N2;

    // Compute delta = 2^W - q for W > 32
    if (p.W > 32) {
        // Compute (2^W - q) in L limbs
        std::vector<uint32_t> diff(p.L, 0);
        uint32_t w_mod = p.W % 32;
        uint64_t borrow = 0;
        for (uint32_t i = 0; i < p.L; ++i) {
            uint64_t top_bit = 0;
            if (w_mod != 0 && i == p.L - 1) top_bit = 1ULL << w_mod;
            uint64_t sub = static_cast<uint64_t>(p.q.data[i]) + borrow;
            if (top_bit >= sub) {
                diff[i] = static_cast<uint32_t>(top_bit - sub);
                borrow = 0;
            } else {
                diff[i] = static_cast<uint32_t>((1ULL << 32) + top_bit - sub);
                borrow = 1;
            }
        }
        // Check that diff fits in uint32_t
        for (uint32_t i = 1; i < p.L; ++i) {
            if (diff[i] != 0) {
                throw std::runtime_error("2^W - q exceeds 32 bits");
            }
        }
        s->delta = diff[0];
    }

    // Select K 31-bit NTT primes p_r < 2^31, p_r = 1 (mod 2N)
    // Requirement: prod(p_r) > 4 * N * q^2  <=>  sum log2(p_r) > 2*W + log2_N + 2
    const double req_bits = 2.0 * static_cast<double>(p.W) + static_cast<double>(log2_N) + 16.0;
    const uint32_t step = 2u * p.N;
    uint32_t cand = (1u << 31) - step + 1u;

    std::vector<uint32_t> prime_list;
    double acc_bits = 0.0;
    while (acc_bits < req_bits && cand > (1u << 29)) {
        if (is_prime_u32(cand)) {
            prime_list.push_back(cand);
            acc_bits += std::log2(static_cast<double>(cand));
        }
        if (cand <= step) break;
        cand -= step;
    }
    if (acc_bits < req_bits || prime_list.size() > MAX_K) {
        throw std::runtime_error("failed to collect sufficient NTT primes");
    }

    s->K = static_cast<uint32_t>(prime_list.size());
    s->B_chunk = std::min(p.B, MAX_B_CHUNK);
    s->coeffs_elems = static_cast<size_t>(p.B) * p.N * p.L;

    // Precompute CRT constants mod q and mod p_r
    BigModQ modq{p.L, p.W, p.q.data, s->delta};
    std::vector<uint32_t> M_q(p.L, 0);
    M_q[0] = 1;
    modq.reduce_inplace(M_q);
    for (uint32_t pr : prime_list) {
        M_q = modq.mul_u32_mod_q(M_q, pr);
    }

    std::vector<uint32_t> h_Mr_q(static_cast<size_t>(s->K) * p.L, 0);
    for (uint32_t r = 0; r < s->K; ++r) {
        std::vector<uint32_t> acc(p.L, 0);
        acc[0] = 1;
        modq.reduce_inplace(acc);
        for (uint32_t j = 0; j < s->K; ++j) {
            if (j != r) acc = modq.mul_u32_mod_q(acc, prime_list[j]);
        }
        std::memcpy(h_Mr_q.data() + static_cast<size_t>(r) * p.L, acc.data(), p.L * sizeof(uint32_t));
    }

    // Build host tables for primes and twiddles
    const uint32_t K = s->K;
    const uint32_t N = s->N;
    const uint32_t N1 = s->N1;
    const uint32_t N2 = s->N2;
    const uint32_t L = s->L;

    std::vector<PrimeMeta> h_primes(K);
    std::vector<uint32_t> h_pow2_limbs(static_cast<size_t>(K) * L);

    std::vector<uint32_t> h_w1(K * N1), h_w1_s(K * N1), h_w1_inv(K * N1), h_w1_inv_s(K * N1);
    std::vector<uint32_t> h_w2(K * N2), h_w2_s(K * N2), h_w2_inv(K * N2), h_w2_inv_s(K * N2);
    std::vector<uint32_t> h_psi1(K * N1), h_psi1_s(K * N1), h_psi2(K * N2), h_psi2_s(K * N2);
    std::vector<uint32_t> h_ipsi1(K * N1), h_ipsi1_s(K * N1), h_ipsi2(K * N2), h_ipsi2_s(K * N2);
    std::vector<uint32_t> h_wmid(static_cast<size_t>(K) * N);
    std::vector<uint32_t> h_wmid_s(static_cast<size_t>(K) * N);
    std::vector<uint32_t> h_wmid_inv(static_cast<size_t>(K) * N);
    std::vector<uint32_t> h_wmid_inv_s(static_cast<size_t>(K) * N);

    auto shoup_of = [](uint32_t w, uint32_t pr) -> uint32_t {
        return static_cast<uint32_t>((static_cast<uint64_t>(w) << 32) / pr);
    };

    for (uint32_t r = 0; r < K; ++r) {
        const uint32_t pr = prime_list[r];
        uint64_t Mr_mod_pr = 1;
        for (uint32_t j = 0; j < K; ++j) {
            if (j != r) Mr_mod_pr = (Mr_mod_pr * (prime_list[j] % pr)) % pr;
        }
        const uint32_t inv_Mr = pow_mod_u32(static_cast<uint32_t>(Mr_mod_pr), pr - 2, pr);

        PrimeMeta pm{};
        pm.p = pr;
        pm.mu64 = static_cast<uint64_t>((static_cast<__uint128_t>(1) << 64) / pr);
        pm.pow2_32 = static_cast<uint32_t>((1ULL << 32) % pr);
        pm.pow2_64 = static_cast<uint32_t>((static_cast<__uint128_t>(1) << 64) % pr);
        pm.inv_Mr = inv_Mr;
        pm.inv_Mr_shoup = shoup_of(inv_Mr, pr);
        pm.inv_p_double = 1.0 / static_cast<double>(pr);
        h_primes[r] = pm;

        uint64_t pw = 1;
        for (uint32_t l = 0; l < L; ++l) {
            h_pow2_limbs[static_cast<size_t>(r) * L + l] = static_cast<uint32_t>(pw);
            pw = (pw * pm.pow2_32) % pr;
        }

        const uint32_t psi = find_primitive_2N_root(pr, N);
        const uint32_t psi_inv = pow_mod_u32(psi, pr - 2, pr);
        const uint32_t omega = mul_mod_u32(psi, psi, pr);
        const uint32_t omega_inv = mul_mod_u32(psi_inv, psi_inv, pr);
        const uint32_t N_inv = pow_mod_u32(N, pr - 2, pr);

        const uint32_t omega1 = pow_mod_u32(omega, N2, pr);
        const uint32_t omega1_inv = pow_mod_u32(omega_inv, N2, pr);
        const uint32_t omega2 = pow_mod_u32(omega, N1, pr);
        const uint32_t omega2_inv = pow_mod_u32(omega_inv, N1, pr);

        uint32_t cur = 1, cur_inv = 1;
        for (uint32_t i = 0; i < N1; ++i) {
            h_w1[r * N1 + i] = cur;
            h_w1_s[r * N1 + i] = shoup_of(cur, pr);
            h_w1_inv[r * N1 + i] = cur_inv;
            h_w1_inv_s[r * N1 + i] = shoup_of(cur_inv, pr);
            cur = mul_mod_u32(cur, omega1, pr);
            cur_inv = mul_mod_u32(cur_inv, omega1_inv, pr);
        }

        cur = 1; cur_inv = 1;
        for (uint32_t i = 0; i < N2; ++i) {
            h_w2[r * N2 + i] = cur;
            h_w2_s[r * N2 + i] = shoup_of(cur, pr);
            h_w2_inv[r * N2 + i] = cur_inv;
            h_w2_inv_s[r * N2 + i] = shoup_of(cur_inv, pr);
            cur = mul_mod_u32(cur, omega2, pr);
            cur_inv = mul_mod_u32(cur_inv, omega2_inv, pr);
        }

        const uint32_t psi_N2 = pow_mod_u32(psi, N2, pr);
        const uint32_t psi_inv_N2 = pow_mod_u32(psi_inv, N2, pr);
        cur = 1;
        cur_inv = N_inv; // fold N^{-1} into inv_psi1
        for (uint32_t i = 0; i < N1; ++i) {
            h_psi1[r * N1 + i] = cur;
            h_psi1_s[r * N1 + i] = shoup_of(cur, pr);
            h_ipsi1[r * N1 + i] = cur_inv;
            h_ipsi1_s[r * N1 + i] = shoup_of(cur_inv, pr);
            cur = mul_mod_u32(cur, psi_N2, pr);
            cur_inv = mul_mod_u32(cur_inv, psi_inv_N2, pr);
        }

        cur = 1;
        cur_inv = 1;
        for (uint32_t i = 0; i < N2; ++i) {
            h_psi2[r * N2 + i] = cur;
            h_psi2_s[r * N2 + i] = shoup_of(cur, pr);
            h_ipsi2[r * N2 + i] = cur_inv;
            h_ipsi2_s[r * N2 + i] = shoup_of(cur_inv, pr);
            cur = mul_mod_u32(cur, psi, pr);
            cur_inv = mul_mod_u32(cur_inv, psi_inv, pr);
        }

        for (uint32_t k1 = 0; k1 < N1; ++k1) {
            const uint32_t base_w = pow_mod_u32(omega, k1, pr);
            const uint32_t base_wi = pow_mod_u32(omega_inv, k1, pr);
            uint32_t cw = 1, cwi = 1;
            const size_t row_off = static_cast<size_t>(r) * N + static_cast<size_t>(k1) * N2;
            for (uint32_t n2 = 0; n2 < N2; ++n2) {
                h_wmid[row_off + n2] = cw;
                h_wmid_s[row_off + n2] = shoup_of(cw, pr);
                h_wmid_inv[row_off + n2] = cwi;
                h_wmid_inv_s[row_off + n2] = shoup_of(cwi, pr);
                cw = mul_mod_u32(cw, base_w, pr);
                cwi = mul_mod_u32(cwi, base_wi, pr);
            }
        }
    }

    // Allocate device memory & upload constants
    check_cuda(cudaFree(nullptr), "cuda init");

    // Keep large buffers on brk heap rather than mmap/munmap so repeated
    // allocations across timed cases do not pay kernel page-fault overhead.
    mallopt(M_MMAP_MAX, 0);
    mallopt(M_TRIM_THRESHOLD, -1);

    const size_t io_bytes = s->coeffs_elems * sizeof(uint32_t);
    if (io_bytes >= STAGE_BYTES) {
        std::vector<uint32_t> warm(s->coeffs_elems, 0);
        volatile uint32_t touch = warm[0];
        (void)touch;
        s->use_staging = true;
        for (int i = 0; i < 2; ++i) {
            check_cuda(cudaHostAlloc(&s->h_stage[i], STAGE_BYTES, cudaHostAllocDefault), "cudaHostAlloc stage");
            check_cuda(cudaStreamCreate(&s->copy_streams[i]), "cudaStreamCreate copy");
        }
    }
    check_cuda(cudaMalloc(&s->d_a, io_bytes), "cudaMalloc d_a");
    check_cuda(cudaMalloc(&s->d_b, io_bytes), "cudaMalloc d_b");
    check_cuda(cudaMalloc(&s->d_c, io_bytes), "cudaMalloc d_c");
    check_cuda(cudaMalloc(&s->d_q, static_cast<size_t>(L) * sizeof(uint32_t)), "cudaMalloc d_q");
    check_cuda(cudaMemcpy(s->d_q, p.q.data.data(), L * sizeof(uint32_t), cudaMemcpyHostToDevice), "upload q");

    const size_t rns_bytes = static_cast<size_t>(K) * s->B_chunk * N * sizeof(uint32_t);
    check_cuda(cudaMalloc(&s->d_buf0, rns_bytes), "cudaMalloc d_buf0");
    check_cuda(cudaMalloc(&s->d_buf1, rns_bytes), "cudaMalloc d_buf1");
    check_cuda(cudaMalloc(&s->d_buf2, rns_bytes), "cudaMalloc d_buf2");
    check_cuda(cudaMalloc(&s->d_buf3, rns_bytes), "cudaMalloc d_buf3");

    auto upload = [](auto** dst, const auto& vec, const char* name) {
        size_t bytes = vec.size() * sizeof(vec[0]);
        check_cuda(cudaMalloc(dst, bytes), name);
        check_cuda(cudaMemcpy(*dst, vec.data(), bytes, cudaMemcpyHostToDevice), name);
    };

    upload(&s->d_primes, h_primes, "d_primes");
    upload(&s->d_pow2_limbs, h_pow2_limbs, "d_pow2_limbs");
    upload(&s->d_w1, h_w1, "d_w1");
    upload(&s->d_w1_shoup, h_w1_s, "d_w1_shoup");
    upload(&s->d_w1_inv, h_w1_inv, "d_w1_inv");
    upload(&s->d_w1_inv_shoup, h_w1_inv_s, "d_w1_inv_shoup");
    upload(&s->d_w2, h_w2, "d_w2");
    upload(&s->d_w2_shoup, h_w2_s, "d_w2_shoup");
    upload(&s->d_w2_inv, h_w2_inv, "d_w2_inv");
    upload(&s->d_w2_inv_shoup, h_w2_inv_s, "d_w2_inv_shoup");
    upload(&s->d_psi1, h_psi1, "d_psi1");
    upload(&s->d_psi1_shoup, h_psi1_s, "d_psi1_shoup");
    upload(&s->d_psi2, h_psi2, "d_psi2");
    upload(&s->d_psi2_shoup, h_psi2_s, "d_psi2_shoup");
    upload(&s->d_inv_psi1, h_ipsi1, "d_inv_psi1");
    upload(&s->d_inv_psi1_shoup, h_ipsi1_s, "d_inv_psi1_shoup");
    upload(&s->d_inv_psi2, h_ipsi2, "d_inv_psi2");
    upload(&s->d_inv_psi2_shoup, h_ipsi2_s, "d_inv_psi2_shoup");
    upload(&s->d_w_mid, h_wmid, "d_w_mid");
    upload(&s->d_w_mid_shoup, h_wmid_s, "d_w_mid_shoup");
    upload(&s->d_w_mid_inv, h_wmid_inv, "d_w_mid_inv");
    upload(&s->d_w_mid_inv_shoup, h_wmid_inv_s, "d_w_mid_inv_shoup");
    upload(&s->d_Mr_q, h_Mr_q, "d_Mr_q");
    upload(&s->d_M_q, M_q, "d_M_q");

    return s;
}

void fherma_h2d(void* state, const fherma::Inputs& in) {
    auto* s = static_cast<State*>(state);
    const size_t bytes = s->coeffs_elems * sizeof(uint32_t);
    if (!s->use_staging) {
        check_cuda(cudaMemcpy(s->d_a, in.a.data.data(), bytes, cudaMemcpyHostToDevice), "h2d a");
        check_cuda(cudaMemcpy(s->d_b, in.b.data.data(), bytes, cudaMemcpyHostToDevice), "h2d b");
        return;
    }

    auto copy_buf = [&](uint32_t* d_dst, const uint32_t* h_src) {
        const auto* src = reinterpret_cast<const char*>(h_src);
        auto* dst = reinterpret_cast<char*>(d_dst);
        size_t chunk_idx = 0;
        for (size_t off = 0; off < bytes; off += STAGE_BYTES, ++chunk_idx) {
            const int cur = static_cast<int>(chunk_idx & 1u);
            const size_t len = std::min(STAGE_BYTES, bytes - off);
            check_cuda(cudaStreamSynchronize(s->copy_streams[cur]), "h2d sync");
            parallel_memcpy(s->h_stage[cur], src + off, len);
            check_cuda(cudaMemcpyAsync(dst + off, s->h_stage[cur], len,
                                       cudaMemcpyHostToDevice, s->copy_streams[cur]),
                       "h2d async");
        }
    };
    copy_buf(s->d_a, in.a.data.data());
    copy_buf(s->d_b, in.b.data.data());
    check_cuda(cudaStreamSynchronize(s->copy_streams[0]), "h2d final sync 0");
    check_cuda(cudaStreamSynchronize(s->copy_streams[1]), "h2d final sync 1");
}

fherma::Outputs fherma_run(void* state, const fherma::Inputs&) {
    auto* s = static_cast<State*>(state);

    const uint32_t N = s->N;
    const uint32_t N1 = s->N1;
    const uint32_t N2 = s->N2;
    const uint32_t K = s->K;
    const uint32_t L = s->L;
    const uint32_t B = s->B;
    const uint32_t B_chunk = s->B_chunk;

    const uint32_t tile_c = std::min(STEP1_TILE_C, N2);
    const uint32_t num_col_tiles = N2 / tile_c;
    const uint32_t step1_by = std::min(16u, N1);
    const dim3 step1_block(tile_c, step1_by);
    const uint32_t step2_threads = std::max(1u, N2 / 2);
    const uint32_t red_tiles = (N + 31u) / 32u;
    const uint32_t crt_blocks = (N + CRT_BLOCK - 1u) / CRT_BLOCK;

    for (uint32_t b_off = 0; b_off < B; b_off += B_chunk) {
        const uint32_t b_cur = std::min(B_chunk, B - b_off);

        // 1. Wide-int -> RNS residues
        reduce_all_primes_kernel<<<dim3(red_tiles, b_cur), 256>>>(
            s->d_a, s->d_b, s->d_primes, s->d_pow2_limbs,
            s->d_buf0, s->d_buf1, b_off, B_chunk, N, L, K);

        // 2. Step 1 (column forward NTTs)
        ntt_step1_kernel<<<dim3(num_col_tiles, b_cur, K), step1_block>>>(
            s->d_buf0, s->d_buf1, s->d_buf2, s->d_buf3,
            s->d_primes, s->d_w1, s->d_w1_shoup,
            s->d_psi1, s->d_psi1_shoup, s->d_psi2, s->d_psi2_shoup,
            s->d_w_mid, s->d_w_mid_shoup,
            B_chunk, N, N1, N2, s->log2_N1);

        // 3. Step 2 (fused row forward + pointwise + row inverse)
        ntt_step2_fused_kernel<<<dim3(N1, b_cur, K), step2_threads>>>(
            s->d_buf2, s->d_buf3, s->d_buf0,
            s->d_primes, s->d_w2, s->d_w2_shoup,
            s->d_w2_inv, s->d_w2_inv_shoup,
            B_chunk, N, N2);

        // 4. Step 3 (column inverse NTTs + N^{-1} * psi^{-n})
        ntt_step3_kernel<<<dim3(num_col_tiles, b_cur, K), step1_block>>>(
            s->d_buf0, s->d_buf1,
            s->d_primes, s->d_w1_inv, s->d_w1_inv_shoup,
            s->d_inv_psi1, s->d_inv_psi1_shoup,
            s->d_inv_psi2, s->d_inv_psi2_shoup,
            s->d_w_mid_inv, s->d_w_mid_inv_shoup,
            B_chunk, N, N1, N2, s->log2_N1);

        // 5. Exact CRT reconstruction mod q
        crt_reconstruct_kernel<<<dim3(crt_blocks, b_cur), CRT_BLOCK>>>(
            s->d_buf1, s->d_primes, s->d_Mr_q, s->d_M_q, s->d_q, s->d_c,
            b_off, B_chunk, N, s->W, L, K, s->delta);
    }

    check_cuda(cudaGetLastError(), "kernel launch");
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    return fherma::Outputs{};
}

fherma::Outputs fherma_d2h(void* state, fherma::Outputs answer) {
    auto* s = static_cast<State*>(state);
    answer.c.shape = {
        static_cast<int64_t>(s->B),
        static_cast<int64_t>(s->N),
        static_cast<int64_t>(s->L)
    };
    answer.c.data.resize(s->coeffs_elems);
    const size_t bytes = s->coeffs_elems * sizeof(uint32_t);
    if (!s->use_staging) {
        check_cuda(cudaMemcpy(answer.c.data.data(), s->d_c, bytes,
                              cudaMemcpyDeviceToHost),
                   "d2h c");
        return answer;
    }

    const auto* src = reinterpret_cast<const char*>(s->d_c);
    auto* dst = reinterpret_cast<char*>(answer.c.data.data());
    const size_t num_chunks = (bytes + STAGE_BYTES - 1) / STAGE_BYTES;
    if (num_chunks > 0) {
        const size_t len0 = std::min(STAGE_BYTES, bytes);
        check_cuda(cudaMemcpyAsync(s->h_stage[0], src, len0,
                                   cudaMemcpyDeviceToHost, s->copy_streams[0]),
                   "d2h async 0");
    }
    for (size_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
        const int cur = static_cast<int>(chunk_idx & 1u);
        const size_t off = chunk_idx * STAGE_BYTES;
        const size_t len = std::min(STAGE_BYTES, bytes - off);
        if (chunk_idx + 1 < num_chunks) {
            const int nxt = 1 - cur;
            const size_t nxt_off = (chunk_idx + 1) * STAGE_BYTES;
            const size_t nxt_len = std::min(STAGE_BYTES, bytes - nxt_off);
            check_cuda(cudaMemcpyAsync(s->h_stage[nxt], src + nxt_off, nxt_len,
                                       cudaMemcpyDeviceToHost, s->copy_streams[nxt]),
                       "d2h async nxt");
        }
        check_cuda(cudaStreamSynchronize(s->copy_streams[cur]), "d2h sync");
        parallel_memcpy(dst + off, s->h_stage[cur], len);
    }
    return answer;
}

void fherma_free(void* state) {
    auto* s = static_cast<State*>(state);
    if (!s) return;
    if (s->use_staging) {
        for (int i = 0; i < 2; ++i) {
            if (s->copy_streams[i]) cudaStreamDestroy(s->copy_streams[i]);
            if (s->h_stage[i]) cudaFreeHost(s->h_stage[i]);
        }
    }
    cudaFree(s->d_a);
    cudaFree(s->d_b);
    cudaFree(s->d_c);
    cudaFree(s->d_q);
    cudaFree(s->d_buf0);
    cudaFree(s->d_buf1);
    cudaFree(s->d_buf2);
    cudaFree(s->d_buf3);
    cudaFree(s->d_primes);
    cudaFree(s->d_pow2_limbs);
    cudaFree(s->d_w1);
    cudaFree(s->d_w1_shoup);
    cudaFree(s->d_w1_inv);
    cudaFree(s->d_w1_inv_shoup);
    cudaFree(s->d_w2);
    cudaFree(s->d_w2_shoup);
    cudaFree(s->d_w2_inv);
    cudaFree(s->d_w2_inv_shoup);
    cudaFree(s->d_psi1);
    cudaFree(s->d_psi1_shoup);
    cudaFree(s->d_psi2);
    cudaFree(s->d_psi2_shoup);
    cudaFree(s->d_inv_psi1);
    cudaFree(s->d_inv_psi1_shoup);
    cudaFree(s->d_inv_psi2);
    cudaFree(s->d_inv_psi2_shoup);
    cudaFree(s->d_w_mid);
    cudaFree(s->d_w_mid_shoup);
    cudaFree(s->d_w_mid_inv);
    cudaFree(s->d_w_mid_inv_shoup);
    cudaFree(s->d_Mr_q);
    cudaFree(s->d_M_q);
    delete s;
}
