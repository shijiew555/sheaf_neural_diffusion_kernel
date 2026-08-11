// kernel 3 - optimized forward. Same fusion boundary as kernels 1 and 2, same
// block-per-node CSR walk; what changes is how many instructions a block issues
// per edge and how many blocks are resident per SM.
//
// Stage numbers follow the algorithm description in eagle-interview.pdf:
//   stage 2, edge MLP:      theta = tanh(W_phi [z_v; z_u]) = tanh(W_L z_v + W_R z_u).
//                           The python wrapper computes P = W_L z and R = W_R z for
//                           every node with one GEMM per step; this kernel finishes
//                           the per-edge half, theta = tanh(P_v + R_u), for both
//                           edge orientations. No theta, Q, or B ever hits DRAM,
//                           and rev is not needed because the reverse map is
//                           recomputed locally from the same two nodes.
//   stage 3, orthogonal map: Householder product, one lane per column of Q.
//   stage 4, diffusion op:   B = Q_vu^T Q_uv * s_v s_u, message B z_u, accumulated
//                           over the CSR segment of node v in fixed edge order,
//                           which makes the reduction bitwise deterministic.
//   stage 5, euler update:  Z' = z - alpha (c z - sum of messages).
// Stage 1 (dense mixing) and stage 6 (residual) run once per layer in pytorch.
//
// Changes against the kernel 1/2 forward, each named in experiments.md:
//   K3-1  the kernel is templated on d (dispatched 2..16; the D = 0
//         instantiation keeps runtime d as the fallback), so every inner loop
//         unrolls and tril_idx constant-folds; the message pass maps warp ->
//         row, lane -> feature column, which deletes the per-thread t/f and
//         t%f integer divisions instead of making them cheaper.
//   K3-2  __launch_bounds__(256, 8) caps registers at 32 so 16 blocks are
//         resident per SM instead of 8 (see the comment at the kernel).
// Both preserve the order of every floating point sum: each accumulator element
// still has exactly one writer per edge and the b-sum stays in ascending order,
// so the output is bitwise identical to kernel 2's forward.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <algorithm>  // std::max, std::min in the launcher

namespace {

template <typename T> __device__ __forceinline__ T dev_tanh(T x);
template <> __device__ __forceinline__ float dev_tanh(float x) { return tanhf(x); }
template <> __device__ __forceinline__ double dev_tanh(double x) { return tanh(x); }

// index of (j,i), j > i, in the strict lower triangle, column major
__device__ __forceinline__ int tril_idx(int j, int i, int d) {
    return i * (d - 1) - i * (i - 1) / 2 + (j - i - 1);
}

// stage 3: Q = H_0 H_1 ... H_{d-2}, lane j owns column j of Q (row major, d x d).
// Column j never reads another column, so lanes need no sync until the block
// barrier after the call. D is the compile-time d, or 0 for runtime d.
template <typename T, int D>
__device__ void householder_cols(const T* __restrict__ th, T* __restrict__ Q,
                                 int d_rt, int j) {
    const int d = D ? D : d_rt;
    #pragma unroll
    for (int l = 0; l < d; ++l) Q[l * d + j] = (l == j) ? T(1) : T(0);
    #pragma unroll
    for (int i = d - 2; i >= 0; --i) {
        // v = column i of A: zeros above the diagonal, 1 on it, theta below
        T vtv = T(1);
        T w = Q[i * d + j];  // v^T Q, column j
        #pragma unroll
        for (int l = i + 1; l < d; ++l) {
            const T vl = th[tril_idx(l, i, d)];
            vtv += vl * vl;
            w += vl * Q[l * d + j];
        }
        #pragma unroll
        for (int l = i; l < d; ++l) {
            const T vl = (l == i) ? T(1) : th[tril_idx(l, i, d)];
            Q[l * d + j] -= T(2) * (vl / vtv * w);
        }
    }
}

// D is the compile-time d (the switch in the launcher instantiates 2..16), or 0
// for the runtime-d fallback, which keeps arbitrary shapes correct.
// K3-2: __launch_bounds__(256, 8) caps registers at 32 so 16 blocks of 128
// threads fit per SM; the K3-1 build took 64 registers, which limited residency
// to 8 blocks, 50% occupancy. The other sweep point, (256, 6) = 42 registers =
// 12 blocks, measured slower (G1 30.0 vs 27.2 ms, G2 216.9 vs 187.9 ms), so
// full residency wins. nt is capped at 256 in the launcher to match.
template <typename T, int D>
__global__ void __launch_bounds__(256, 8) sheaf_step_kernel(
    const T* __restrict__ Zin, T* __restrict__ Zout,
    const T* __restrict__ PR,            // (n, 2k), P rows then R rows
    const int64_t* __restrict__ rowptr,  // (n+1), CSR over the row-sorted edges
    const int32_t* __restrict__ col,     // (M)
    const T* __restrict__ s,             // (n), (deg+1)^-1/2
    const T* __restrict__ c,             // (n), deg/(deg+1)
    const T* __restrict__ alpha,         // scalar, 0.5*sigmoid(gamma)
    int d_rt, int f, int k_rt) {
    const int d = D ? D : d_rt;
    const int k = D ? D * (D - 1) / 2 : k_rt;
    const int v = blockIdx.x;
    const int df = d * f;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int nwarps = nt >> 5;

    extern __shared__ unsigned char smraw[];
    T* zv = reinterpret_cast<T*>(smraw);  // df
    T* zu = zv + df;                      // df
    T* acc = zu + df;                     // df
    T* Qv = acc + df;                     // d*d
    T* Qu = Qv + d * d;                   // d*d
    T* B = Qu + d * d;                    // d*d
    T* thv = B + d * d;                   // k, theta of (v,u)
    T* thu = thv + k;                     // k, theta of (u,v)
    T* prv = thu + k;                     // 2k, P_v then R_v
    T* pru = prv + 2 * k;                 // 2k, P_u then R_u

    for (int t = tid; t < df; t += nt) {
        zv[t] = Zin[(int64_t)v * df + t];
        acc[t] = T(0);
    }
    for (int t = tid; t < 2 * k; t += nt) prv[t] = PR[(int64_t)v * 2 * k + t];
    const T sv = s[v];
    __syncthreads();

    const int64_t e0 = rowptr[v], e1 = rowptr[v + 1];
    for (int64_t e = e0; e < e1; ++e) {
        const int u = col[e];
        for (int t = tid; t < df; t += nt) zu[t] = Zin[(int64_t)u * df + t];
        for (int t = tid; t < 2 * k; t += nt) pru[t] = PR[(int64_t)u * 2 * k + t];
        __syncthreads();

        // stage 2, per-edge half of the MLP, both orientations
        for (int t = tid; t < k; t += nt) {
            thv[t] = dev_tanh(prv[t] + pru[k + t]);
            thu[t] = dev_tanh(pru[t] + prv[k + t]);
        }
        __syncthreads();

        // stage 3, one warp per orientation, one lane per column
        if (warp == 0 && lane < d) householder_cols<T, D>(thv, Qv, d_rt, lane);
        if (warp == 1 && lane < d) householder_cols<T, D>(thu, Qu, d_rt, lane);
        __syncthreads();

        // stage 4, transport map B = Q_vu^T Q_uv * s_v s_u; strided so the
        // runtime-d fallback stays correct when d*d exceeds the capped nt
        for (int t = tid; t < d * d; t += nt) {
            const int i = t / d, j = t % d;
            T b = T(0);
            #pragma unroll
            for (int l = 0; l < d; ++l) b += Qv[l * d + i] * Qu[l * d + j];
            B[t] = b * (sv * s[u]);
        }
        __syncthreads();

        // stage 4, message B z_u; fixed edge order keeps the sum deterministic.
        // warp -> row a, lane -> feature column j: no integer division, and the
        // b-sum order and the single writer per element match kernel 2 exactly
        for (int a = warp; a < d; a += nwarps) {
            for (int j = lane; j < f; j += 32) {
                T m = T(0);
                #pragma unroll
                for (int b = 0; b < d; ++b) m += B[a * d + b] * zu[b * f + j];
                acc[a * f + j] += m;
            }
        }
        __syncthreads();
    }

    // stage 4 tail + stage 5: LZ = c z - acc, then the euler step
    const T al = alpha[0], cv = c[v];
    for (int t = tid; t < df; t += nt) {
        const T lz = cv * zv[t] - acc[t];
        Zout[(int64_t)v * df + t] = zv[t] - al * lz;
    }
}

template <typename T, int D>
void launch_step(const torch::Tensor& Zin, torch::Tensor& Zout,
                 const torch::Tensor& PR, const torch::Tensor& rowptr,
                 const torch::Tensor& col, const torch::Tensor& s,
                 const torch::Tensor& c, const torch::Tensor& alpha,
                 int d, int f, int k) {
    const int64_t n = Zin.size(0);
    const int df = d * f;
    // capped at 256 to match __launch_bounds__; strided loops cover df > nt
    int nt = std::max<int>({64, d * d, std::min<int>(df, 256)});
    nt = (nt + 31) / 32 * 32;
    const size_t smem = (3 * df + 3 * d * d + 6 * k) * sizeof(T);

    auto kernel = sheaf_step_kernel<T, D>;
    if (smem > 48 * 1024)
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             smem);
    kernel<<<(unsigned)n, nt, smem, at::cuda::getCurrentCUDAStream()>>>(
        Zin.data_ptr<T>(), Zout.data_ptr<T>(), PR.data_ptr<T>(),
        rowptr.data_ptr<int64_t>(), col.data_ptr<int32_t>(), s.data_ptr<T>(),
        c.data_ptr<T>(), alpha.data_ptr<T>(), d, f, k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void sheaf_step(torch::Tensor Zin, torch::Tensor Zout, torch::Tensor PR,
                torch::Tensor rowptr, torch::Tensor col, torch::Tensor s,
                torch::Tensor c, torch::Tensor alpha,
                int64_t d, int64_t f, int64_t k) {
    TORCH_CHECK(Zin.is_cuda() && Zin.is_contiguous(), "Zin must be contiguous cuda");
    TORCH_CHECK(Zout.sizes() == Zin.sizes() && Zout.is_contiguous());
    TORCH_CHECK(PR.is_contiguous() && PR.scalar_type() == Zin.scalar_type());
    TORCH_CHECK(rowptr.scalar_type() == torch::kInt64);
    TORCH_CHECK(col.scalar_type() == torch::kInt32 && col.is_contiguous());
    TORCH_CHECK(d >= 2 && d <= 32, "d must be in [2, 32]");

#define SHEAF_STEP_CASE(D_)                                                    \
    case D_:                                                                   \
        launch_step<scalar_t, D_>(Zin, Zout, PR, rowptr, col, s, c, alpha,     \
                                  (int)d, (int)f, (int)k);                     \
        break;
    AT_DISPATCH_FLOATING_TYPES(Zin.scalar_type(), "sheaf_step", [&] {
        switch (d) {
            SHEAF_STEP_CASE(2) SHEAF_STEP_CASE(3) SHEAF_STEP_CASE(4)
            SHEAF_STEP_CASE(5) SHEAF_STEP_CASE(6) SHEAF_STEP_CASE(7)
            SHEAF_STEP_CASE(8) SHEAF_STEP_CASE(9) SHEAF_STEP_CASE(10)
            SHEAF_STEP_CASE(11) SHEAF_STEP_CASE(12) SHEAF_STEP_CASE(13)
            SHEAF_STEP_CASE(14) SHEAF_STEP_CASE(15) SHEAF_STEP_CASE(16)
            default:  // runtime-d fallback, arbitrary shapes stay correct
                launch_step<scalar_t, 0>(Zin, Zout, PR, rowptr, col, s, c,
                                         alpha, (int)d, (int)f, (int)k);
        }
    });
#undef SHEAF_STEP_CASE
}
