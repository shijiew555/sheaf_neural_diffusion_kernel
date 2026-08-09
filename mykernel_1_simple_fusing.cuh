// kernel 1 - simple fusing. One fused kernel per diffusion step.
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
// One thread block per node; edges of the node are walked sequentially.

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
// barrier after the call.
template <typename T>
__device__ void householder_cols(const T* __restrict__ th, T* __restrict__ Q,
                                 int d, int j) {
    for (int l = 0; l < d; ++l) Q[l * d + j] = (l == j) ? T(1) : T(0);
    for (int i = d - 2; i >= 0; --i) {
        // v = column i of A: zeros above the diagonal, 1 on it, theta below
        T vtv = T(1);
        T w = Q[i * d + j];  // v^T Q, column j
        for (int l = i + 1; l < d; ++l) {
            const T vl = th[tril_idx(l, i, d)];
            vtv += vl * vl;
            w += vl * Q[l * d + j];
        }
        for (int l = i; l < d; ++l) {
            const T vl = (l == i) ? T(1) : th[tril_idx(l, i, d)];
            Q[l * d + j] -= T(2) * (vl / vtv * w);
        }
    }
}

template <typename T>
__global__ void sheaf_step_kernel(
    const T* __restrict__ Zin, T* __restrict__ Zout,
    const T* __restrict__ PR,            // (n, 2k), P rows then R rows
    const int64_t* __restrict__ rowptr,  // (n+1), CSR over the row-sorted edges
    const int32_t* __restrict__ col,     // (M)
    const T* __restrict__ s,             // (n), (deg+1)^-1/2
    const T* __restrict__ c,             // (n), deg/(deg+1)
    const T* __restrict__ alpha,         // scalar, 0.5*sigmoid(gamma)
    int d, int f, int k) {
    const int v = blockIdx.x;
    const int df = d * f;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;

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
        const int warp = tid >> 5, lane = tid & 31;
        if (warp == 0 && lane < d) householder_cols(thv, Qv, d, lane);
        if (warp == 1 && lane < d) householder_cols(thu, Qu, d, lane);
        __syncthreads();

        // stage 4, transport map B = Q_vu^T Q_uv * s_v s_u
        if (tid < d * d) {
            const int i = tid / d, j = tid % d;
            T b = T(0);
            for (int l = 0; l < d; ++l) b += Qv[l * d + i] * Qu[l * d + j];
            B[tid] = b * (sv * s[u]);
        }
        __syncthreads();

        // stage 4, message B z_u; fixed edge order keeps the sum deterministic
        for (int t = tid; t < df; t += nt) {
            const int a = t / f, j = t % f;
            T m = T(0);
            for (int b = 0; b < d; ++b) m += B[a * d + b] * zu[b * f + j];
            acc[t] += m;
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

    const int64_t n = Zin.size(0);
    const int df = (int)(d * f);
    int nt = std::max<int64_t>({64, d * d, std::min<int64_t>(df, 1024)});
    nt = (nt + 31) / 32 * 32;
    const size_t smem = (3 * df + 3 * d * d + 6 * k) * Zin.element_size();

    AT_DISPATCH_FLOATING_TYPES(Zin.scalar_type(), "sheaf_step", [&] {
        auto kernel = sheaf_step_kernel<scalar_t>;
        if (smem > 48 * 1024)
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 smem);
        kernel<<<(unsigned)n, nt, smem, at::cuda::getCurrentCUDAStream()>>>(
            Zin.data_ptr<scalar_t>(), Zout.data_ptr<scalar_t>(),
            PR.data_ptr<scalar_t>(), rowptr.data_ptr<int64_t>(),
            col.data_ptr<int32_t>(), s.data_ptr<scalar_t>(),
            c.data_ptr<scalar_t>(), alpha.data_ptr<scalar_t>(),
            (int)d, (int)f, (int)k);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
}
