// kernel 4 - warp-specialized forward. Same fusion boundary and block-per-node
// CSR walk as kernel 3; what changes is who fetches, and how many edges each
// small stage covers at once. Designed against reps/k3_2_fwd_g2_ncu_1.ncu-rep,
// where the block barriers and the idle lanes of the per-edge stages are the
// two leading findings (see README.md, section 8).
//
// Changes against the kernel 3 forward:
//   K4-1  batching: theta, Q and B are built for a 16-edge batch at once,
//         8 consumer threads per edge, so the stages that ran on 6..16 of the
//         128 threads now fill the block, and two consumer barriers per batch
//         replace five block barriers per edge.
//   K4-2  warp specialization: a fifth warp stages z_u, PR_u and s_u for the
//         next batch into a two-slot shared-memory ring, one cp.async.bulk
//         (TMA) per edge, synchronized with the consumers through one full and
//         one empty mbarrier per slot. Consumers compute no gather addresses.
//   K4-3  the accumulator moves from shared memory into consumer registers:
//         lane j of warp w holds element (w + 4*ri, j + 32*cj) for the whole
//         segment and writes it once at the end.
// The edge order, the b-sum order, and the one-writer rule are unchanged, so
// the output must stay bitwise identical to kernel 3 (torch.equal).
//
// Shapes this kernel does not cover (step_ok below) are the caller's job: the
// python wrapper falls back to kernel 3, whose runtime-d path covers anything.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <cstdint>

namespace {

constexpr int BATCH = 16;  // edges per ring slot, one batch per consumer pass
constexpr int GROUP = 8;   // consumer threads building theta/Q/B for one edge
constexpr int NCONS = 128; // consumer threads; the fifth warp is the producer
constexpr int NW = NCONS / 32;
constexpr int FMAX = 128;  // per-thread accumulator covers f <= FMAX

template <typename T> __device__ __forceinline__ T dev_tanh(T x);
template <> __device__ __forceinline__ float dev_tanh(float x) { return tanhf(x); }
template <> __device__ __forceinline__ double dev_tanh(double x) { return tanh(x); }

// index of (j,i), j > i, in the strict lower triangle, column major
__device__ __forceinline__ int tril_idx(int j, int i, int d) {
    return i * (d - 1) - i * (i - 1) / 2 + (j - i - 1);
}

// stage 3: Q = H_0 H_1 ... H_{d-2}, one thread owns column j of Q (row major,
// d x d). Identical to kernel 3, so every column is bitwise identical.
template <typename T, int D>
__device__ void householder_cols(const T* __restrict__ th, T* __restrict__ Q,
                                 int j) {
    constexpr int d = D;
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

// mbarrier and TMA primitives, inline PTX because no CUDA C++ wrapper covers
// this producer/consumer pattern without pulling in a token-based API.

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :: "r"(smem_u32(bar)), "r"(count));
}

// makes the initialized mbarriers visible to the TMA unit (async proxy)
__device__ __forceinline__ void fence_proxy_async() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// posts the byte count the current phase must receive; issued before the
// copies so the transaction count can never complete early
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
    asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;"
                 :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
    uint64_t state;
    asm volatile("mbarrier.arrive.shared::cta.b64 %0, [%1];"
                 : "=l"(state) : "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
    asm volatile(
        "{\n\t"
        ".reg .pred P;\n\t"
        "LAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t"
        "@P bra.uni LAB_DONE;\n\t"
        "bra.uni LAB_WAIT;\n\t"
        "LAB_DONE:\n\t"
        "}"
        :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}

// one bulk copy per edge; completion is reported to the slot's full mbarrier
__device__ __forceinline__ void tma_load(void* dst, const void* src,
                                         uint32_t bytes, uint64_t* bar) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [%0], [%1], %2, [%3];"
        :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar))
        : "memory");
}

// consumer-only barrier; the producer must never join a block-wide sync after
// the specialization point, or the ring would serialize
__device__ __forceinline__ void consumer_sync() {
    asm volatile("bar.sync 1, 128;" ::: "memory");
}

constexpr size_t smem_bytes(int d, int f, size_t esize) {
    const int k = d * (d - 1) / 2, df = d * f;
    const size_t elems = 2 * BATCH * df + 2 * BATCH * 2 * k + 2 * BATCH  // ring
                       + df + 2 * k                       // this node's state
                       + 2 * BATCH * k + 3 * BATCH * d * d;  // theta, Q, B
    return 4 * sizeof(uint64_t) + elems * esize;
}

// smem is capped by the launch bounds trade-off in kernel 3's sense: 10 blocks
// of 160 threads per SM at the benchmark shape (22.5 KB fp32 at d=4, f=32)
template <typename T, int D>
__global__ void __launch_bounds__(160, 10) sheaf_step_kernel(
    const T* __restrict__ Zin, T* __restrict__ Zout,
    const T* __restrict__ PR,            // (n, 2k), P rows then R rows
    const int64_t* __restrict__ rowptr,  // (n+1), CSR over the row-sorted edges
    const int32_t* __restrict__ col,     // (M)
    const T* __restrict__ s,             // (n), (deg+1)^-1/2
    const T* __restrict__ c,             // (n), deg/(deg+1)
    const T* __restrict__ alpha,         // scalar, 0.5*sigmoid(gamma)
    int f) {
    constexpr int d = D, k = D * (D - 1) / 2, dd = D * D;
    const int v = blockIdx.x;
    const int df = d * f;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    extern __shared__ unsigned char smraw[];
    uint64_t* full = reinterpret_cast<uint64_t*>(smraw);   // 2, one per slot
    uint64_t* empty = full + 2;                            // 2, one per slot
    T* zu = reinterpret_cast<T*>(smraw + 4 * sizeof(uint64_t));  // 2*BATCH*df
    T* pru = zu + 2 * BATCH * df;                          // 2*BATCH*2k
    T* sus = pru + 2 * BATCH * 2 * k;                      // 2*BATCH
    T* zv = sus + 2 * BATCH;                               // df
    T* prv = zv + df;                                      // 2k
    T* thv = prv + 2 * k;                                  // BATCH*k
    T* thu = thv + BATCH * k;                              // BATCH*k
    T* Qv = thu + BATCH * k;                               // BATCH*dd
    T* Qu = Qv + BATCH * dd;                               // BATCH*dd
    T* Bm = Qu + BATCH * dd;                               // BATCH*dd

    if (tid == 0) {
        mbar_init(&full[0], 32);   // the whole producer warp arrives
        mbar_init(&full[1], 32);
        mbar_init(&empty[0], 1);   // one consumer arrives after consumer_sync
        mbar_init(&empty[1], 1);
        fence_proxy_async();
    }
    __syncthreads();  // the only block-wide barrier; the ring takes over here

    const int64_t e0 = rowptr[v], e1 = rowptr[v + 1];
    const int nbatch = (int)((e1 - e0 + BATCH - 1) / BATCH);

    if (warp == NW) {
        // producer: stage batch b while the consumers process batch b-1
        for (int b = 0; b < nbatch; ++b) {
            const int sl = b & 1;
            if (b >= 2) mbar_wait(&empty[sl], ((b >> 1) - 1) & 1);
            const int64_t eb = e0 + (int64_t)b * BATCH;
            const int nE = (e1 - eb < BATCH) ? (int)(e1 - eb) : BATCH;
            T* zus = zu + sl * BATCH * df;
            T* prs = pru + sl * BATCH * 2 * k;
            if (lane == 0)
                mbar_expect_tx(&full[sl], (uint32_t)(nE * df * sizeof(T)));
            __syncwarp();
            if (lane < nE) {
                const int u = col[eb + lane];
                tma_load(zus + lane * df, Zin + (int64_t)u * df,
                         (uint32_t)(df * sizeof(T)), &full[sl]);
                sus[sl * BATCH + lane] = s[u];
            }
            for (int t = lane; t < nE * 2 * k; t += 32) {
                const int u = col[eb + t / (2 * k)];
                prs[t] = PR[(int64_t)u * 2 * k + t % (2 * k)];
            }
            mbar_arrive(&full[sl]);  // every lane, releasing its own stores
        }
        return;  // consumers own every output element
    }

    for (int t = tid; t < df; t += NCONS) zv[t] = Zin[(int64_t)v * df + t];
    for (int t = tid; t < 2 * k; t += NCONS) prv[t] = PR[(int64_t)v * 2 * k + t];
    const T sv = s[v];
    consumer_sync();

    constexpr int RI = (D + NW - 1) / NW;  // accumulator rows per warp
    constexpr int CJ = FMAX / 32;          // accumulator columns per lane
    T acc[RI][CJ];
    #pragma unroll
    for (int ri = 0; ri < RI; ++ri)
        #pragma unroll
        for (int cj = 0; cj < CJ; ++cj) acc[ri][cj] = T(0);

    const int g = tid / GROUP, sg = tid % GROUP;  // this thread's edge group

    for (int b = 0; b < nbatch; ++b) {
        const int sl = b & 1;
        mbar_wait(&full[sl], (b >> 1) & 1);
        const int64_t eb = e0 + (int64_t)b * BATCH;
        const int nE = (e1 - eb < BATCH) ? (int)(e1 - eb) : BATCH;
        const T* zus = zu + sl * BATCH * df;
        const T* prs = pru + sl * BATCH * 2 * k;

        // stages 2-4a run group-local, so warp syncs are enough between them
        if (g < nE) {
            const T* pg = prs + g * 2 * k;
            for (int t = sg; t < k; t += GROUP) {
                thv[g * k + t] = dev_tanh(prv[t] + pg[k + t]);
                thu[g * k + t] = dev_tanh(pg[t] + prv[k + t]);
            }
        }
        __syncwarp();
        if (g < nE) {
            for (int t = sg; t < 2 * d; t += GROUP) {
                if (t < d) householder_cols<T, D>(thv + g * k, Qv + g * dd, t);
                else householder_cols<T, D>(thu + g * k, Qu + g * dd, t - d);
            }
        }
        __syncwarp();
        if (g < nE) {
            const T ss = sv * sus[sl * BATCH + g];
            for (int t = sg; t < dd; t += GROUP) {
                const int i = t / d, j = t % d;
                T bq = T(0);
                #pragma unroll
                for (int l = 0; l < d; ++l)
                    bq += Qv[g * dd + l * d + i] * Qu[g * dd + l * d + j];
                Bm[g * dd + t] = bq * ss;
            }
        }
        consumer_sync();  // every B of the batch is visible

        // stage 4b: ascending edge order keeps the reduction deterministic
        for (int i = 0; i < nE; ++i) {
            const T* Bi = Bm + i * dd;
            const T* zi = zus + i * df;
            #pragma unroll
            for (int ri = 0; ri < RI; ++ri) {
                const int a = warp + ri * NW;
                if (a < d) {
                    #pragma unroll
                    for (int cj = 0; cj < CJ; ++cj) {
                        const int j = lane + cj * 32;
                        if (j < f) {
                            T m = T(0);
                            #pragma unroll
                            for (int l = 0; l < d; ++l)
                                m += Bi[a * d + l] * zi[l * f + j];
                            acc[ri][cj] += m;
                        }
                    }
                }
            }
        }
        consumer_sync();  // slot and workspace are free to overwrite
        if (tid == 0) mbar_arrive(&empty[sl]);
    }

    // stage 4 tail + stage 5: LZ = c z - acc, then the euler step
    const T al = alpha[0], cv = c[v];
    #pragma unroll
    for (int ri = 0; ri < RI; ++ri) {
        const int a = warp + ri * NW;
        if (a < d) {
            #pragma unroll
            for (int cj = 0; cj < CJ; ++cj) {
                const int j = lane + cj * 32;
                if (j < f) {
                    const int t = a * f + j;
                    const T lz = cv * zv[t] - acc[ri][cj];
                    Zout[(int64_t)v * df + t] = zv[t] - al * lz;
                }
            }
        }
    }
}

template <typename T, int D>
void launch_step(const torch::Tensor& Zin, torch::Tensor& Zout,
                 const torch::Tensor& PR, const torch::Tensor& rowptr,
                 const torch::Tensor& col, const torch::Tensor& s,
                 const torch::Tensor& c, const torch::Tensor& alpha, int f) {
    const int64_t n = Zin.size(0);
    const size_t smem = smem_bytes(D, f, sizeof(T));

    auto kernel = sheaf_step_kernel<T, D>;
    if (smem > 48 * 1024)
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             smem);
    kernel<<<(unsigned)n, 160, smem, at::cuda::getCurrentCUDAStream()>>>(
        Zin.data_ptr<T>(), Zout.data_ptr<T>(), PR.data_ptr<T>(),
        rowptr.data_ptr<int64_t>(), col.data_ptr<int32_t>(), s.data_ptr<T>(),
        c.data_ptr<T>(), alpha.data_ptr<T>(), f);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

// the shapes this kernel covers; the python wrapper falls back to kernel 3
// otherwise. The alignment term is TMA's 16-byte source and size requirement.
bool step_ok(int64_t d, int64_t f, int64_t esize) {
    if (d < 2 || d > 16 || f < 1 || f > FMAX) return false;
    if ((d * f * esize) % 16 != 0) return false;
    return smem_bytes((int)d, (int)f, (size_t)esize) <= 227 * 1024;
}

void sheaf_step(torch::Tensor Zin, torch::Tensor Zout, torch::Tensor PR,
                torch::Tensor rowptr, torch::Tensor col, torch::Tensor s,
                torch::Tensor c, torch::Tensor alpha,
                int64_t d, int64_t f, int64_t k) {
    TORCH_CHECK(Zin.is_cuda() && Zin.is_contiguous(), "Zin must be contiguous cuda");
    TORCH_CHECK(Zout.sizes() == Zin.sizes() && Zout.is_contiguous());
    TORCH_CHECK(PR.is_contiguous() && PR.scalar_type() == Zin.scalar_type());
    TORCH_CHECK(rowptr.scalar_type() == torch::kInt64);
    TORCH_CHECK(col.scalar_type() == torch::kInt32 && col.is_contiguous());
    TORCH_CHECK(step_ok(d, f, Zin.element_size()), "shape not covered; caller must fall back");

#define SHEAF_STEP_CASE(D_)                                                    \
    case D_:                                                                   \
        launch_step<scalar_t, D_>(Zin, Zout, PR, rowptr, col, s, c, alpha,     \
                                  (int)f);                                     \
        break;
    AT_DISPATCH_FLOATING_TYPES(Zin.scalar_type(), "sheaf_step", [&] {
        switch (d) {
            SHEAF_STEP_CASE(2) SHEAF_STEP_CASE(3) SHEAF_STEP_CASE(4)
            SHEAF_STEP_CASE(5) SHEAF_STEP_CASE(6) SHEAF_STEP_CASE(7)
            SHEAF_STEP_CASE(8) SHEAF_STEP_CASE(9) SHEAF_STEP_CASE(10)
            SHEAF_STEP_CASE(11) SHEAF_STEP_CASE(12) SHEAF_STEP_CASE(13)
            SHEAF_STEP_CASE(14) SHEAF_STEP_CASE(15) SHEAF_STEP_CASE(16)
            default: TORCH_CHECK(false, "unreachable: step_ok bounds d");
        }
    });
#undef SHEAF_STEP_CASE
}
