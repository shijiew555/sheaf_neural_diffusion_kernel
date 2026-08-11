// kernel 2 - simple fusing with backward. Forward kernel is kernel 1 unchanged;
// a fused backward step kernel is added below it.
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

#include <algorithm>  // std::max, std::min in the launchers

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

// ---------- backward ----------
//
// Backward of one euler step, same block-per-node mapping as the forward.
// Uses the transport symmetry B_e^T = B_rev(e): the state gradient is a
// message pass with the same maps over the same CSR segment, and both
// orientations' theta gradients are computed locally, so dP_v and dR_v
// accumulate in fixed edge order and per-node outputs are written once.
// Outputs: dZ (n,d,f) without the MLP fold, dPR (n,2k), dAlpha (n,) partials.

// The whole backward is templated on D: at d <= 12 (the python fallback bound)
// every inner loop unrolls and the tril/matrix index arithmetic constant-folds.
// The untemplated first version of this kernel was instruction-bound: ncu
// showed ~7e3 warp instructions per edge, mostly integer division and
// runtime-d loop overhead, at only 43% issue utilization.

// stage 3 forward rebuilt with a suffix stack: stack[i] = Q_{i+1} = H_{i+1}..H_{d-2},
// snapshotted before reflection i is applied. Lane j owns column j, no sync needed.
template <typename T, int D>
__device__ void householder_cols_stack(const T* __restrict__ th, T* __restrict__ Q,
                                       T* __restrict__ stack, int j) {
    #pragma unroll
    for (int l = 0; l < D; ++l) Q[l * D + j] = (l == j) ? T(1) : T(0);
    #pragma unroll
    for (int i = D - 2; i >= 0; --i) {
        #pragma unroll
        for (int l = 0; l < D; ++l) stack[i * D * D + l * D + j] = Q[l * D + j];
        T vtv = T(1);
        T w = Q[i * D + j];
        #pragma unroll
        for (int l = i + 1; l < D; ++l) {
            const T vl = th[tril_idx(l, i, D)];
            vtv += vl * vl;
            w += vl * Q[l * D + j];
        }
        #pragma unroll
        for (int l = i; l < D; ++l) {
            const T vl = (l == i) ? T(1) : th[tril_idx(l, i, D)];
            Q[l * D + j] -= T(2) * (vl / vtv * w);
        }
    }
}

// backward through Q = H_0 .. H_{d-2}: peel one reflection per iteration.
// With Q_i = (I - beta v v^T) Q_{i+1}, S = dQ_i and w = Q_{i+1}^T v:
//   dv       = beta^2 (v^T S w) v - beta (S w + Q_{i+1} S^T v)
//   dQ_{i+1} = (I - beta v v^T) S
// One warp per orientation, lane j owns column j of S; scr is 3*d scratch
// (w, Sw, S^T v). S is destroyed, dth gets all k entries.
template <typename T, int D>
__device__ void householder_backward_cols(const T* __restrict__ th,
                                          const T* __restrict__ stack,
                                          T* __restrict__ S, T* __restrict__ dth,
                                          T* __restrict__ scr, int j) {
    T* w = scr;
    T* sw = scr + D;
    T* stv = scr + 2 * D;
    #pragma unroll
    for (int i = 0; i < D - 1; ++i) {
        const T* Qn = stack + i * D * D;  // Q_{i+1}
        T vtv = T(1);
        #pragma unroll
        for (int l = i + 1; l < D; ++l) {
            const T vl = th[tril_idx(l, i, D)];
            vtv += vl * vl;
        }
        const T beta = T(2) / vtv;
        if (j < D) {
            T acc = Qn[i * D + j];  // w_j = (Q_{i+1}^T v)_j
            #pragma unroll
            for (int l = i + 1; l < D; ++l)
                acc += th[tril_idx(l, i, D)] * Qn[l * D + j];
            w[j] = acc;
        }
        __syncwarp();
        if (j < D) {
            T acc = T(0);           // (S w)_j, row j of S
            #pragma unroll
            for (int b = 0; b < D; ++b) acc += S[j * D + b] * w[b];
            sw[j] = acc;
            acc = S[i * D + j];     // (S^T v)_j = (v^T S)_j
            #pragma unroll
            for (int l = i + 1; l < D; ++l)
                acc += th[tril_idx(l, i, D)] * S[l * D + j];
            stv[j] = acc;
        }
        __syncwarp();
        if (j < D) {
            if (j > i) {
                T qnstv = T(0);     // (Q_{i+1} S^T v)_j
                #pragma unroll
                for (int b = 0; b < D; ++b) qnstv += Qn[j * D + b] * stv[b];
                T vsw = sw[i];      // v^T S w
                #pragma unroll
                for (int l = i + 1; l < D; ++l)
                    vsw += th[tril_idx(l, i, D)] * sw[l];
                const T vj = th[tril_idx(j, i, D)];
                dth[tril_idx(j, i, D)] =
                    beta * beta * vsw * vj - beta * (sw[j] + qnstv);
            }
            // S <- S - beta v (v^T S), column j only
            const T bs = beta * stv[j];
            S[i * D + j] -= bs;
            #pragma unroll
            for (int l = i + 1; l < D; ++l)
                S[l * D + j] -= th[tril_idx(l, i, D)] * bs;
        }
        __syncwarp();
    }
}

// Work split per edge visit, 3 block barriers in the wide path (nt > 64),
// against 5 per edge in the forward kernel:
//   P1 the previous edge's tanh chain (its th/dth are still live), then this
//      edge's theta for both orientations, then Ce = dB_e^T + dB_r, one warp
//      per entry with a shuffle reduction over f
//   P2 warps 0/1 rebuild Q with suffix stacks, one lane per column, while
//      warps >= 2 prefetch the next edge into the other buffer
//   P3 warp 0: dQ_e then householder backward; warp 1: same for dQ_r;
//      warps >= 2: private copy of B, then the accG/accZ message pass
// The last edge's tanh chain runs once after the loop. At nt == 64 there are
// no message warps, so the neighbour load and the message pass run block-wide
// instead, costing two extra barriers per edge.
// All shuffle reductions are fixed binary trees and every accumulator has a
// fixed single writer per element, so the kernel stays bitwise deterministic.
// Without launch bounds ptxas allocates 167 registers and occupancy collapses
// to 3 blocks/SM (18.6% achieved, ncu 2026-08-10); the serial CSR walk needs
// resident warps to hide the z_u/g_u gather latency, so cap registers instead.
// nt is capped at 256 in the launcher to match.
// The 32 registers this forces do make the kernel spill (442e6 spill
// instructions, ~5 GB/step of extra DRAM writes on G2), but resident warps win
// anyway: G2 fwd+bwd measures 1131 ms here against 1164 at (256, 5) and 1223 at
// (256, 4), where 42 and 64 registers respectively remove the spilling. Cutting
// live state so 32 registers suffice without spilling is a kernel 3 item.
template <typename T, int D>
__global__ void __launch_bounds__(256, 8) sheaf_step_backward_kernel(
    const T* __restrict__ Z,             // (n, d, f), step input (checkpoint)
    const T* __restrict__ G,             // (n, d, f), incoming gradient dZ'
    const T* __restrict__ PR,            // (n, 2k)
    T* __restrict__ dZ,                  // (n, d, f), out: without the MLP fold
    T* __restrict__ dPR,                 // (n, 2k), out
    T* __restrict__ dAlpha,              // (n,), out: per-node dalpha partial
    const int64_t* __restrict__ rowptr, const int32_t* __restrict__ col,
    const T* __restrict__ s, const T* __restrict__ c,
    const T* __restrict__ alpha, int f) {
    constexpr int DD = D * D;
    constexpr int K = D * (D - 1) / 2;
    const int v = blockIdx.x;
    const int df = D * f;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int nwarps = nt >> 5;
    const bool wide = nt > 64;  // warps >= 2 exist and own the message pass

    extern __shared__ unsigned char smraw[];
    T* zv = reinterpret_cast<T*>(smraw);  // df each: zv gv accG accZ
    T* gv = zv + df;
    T* accG = gv + df;                    // sum_e B_e g_u
    T* accZ = accG + df;                  // sum_e B_e z_u
    T* zu = accZ + df;                    // 2*df, double-buffered neighbor state
    T* gu = zu + 2 * df;                  // 2*df, double-buffered neighbor grad
    T* Qv = gu + 2 * df;                  // DD each: Qv Qu dQv dQu Ce
    T* Qu = Qv + DD;
    T* dQv = Qu + DD;
    T* dQu = dQv + DD;
    T* Ce = dQu + DD;
    T* Bp = Ce + DD;                      // (nwarps-2)*DD private, or DD if narrow
    T* stackv = Bp + (wide ? (nwarps - 2) * DD : DD);
    T* stacku = stackv + (D - 1) * DD;    // (D-1)*DD each
    T* prv = stacku + (D - 1) * DD;       // 2K
    T* pru = prv + 2 * K;                 // 2*2K, double-buffered
    T* thv = pru + 4 * K;                 // K each: thv thu dthv dthu dP dR
    T* thu = thv + K;
    T* dthv = thu + K;
    T* dthu = dthv + K;
    T* dP = dthu + K;
    T* dR = dP + K;
    T* scr0 = dR + K;                     // 3D each, householder backward scratch
    T* scr1 = scr0 + 3 * D;
    T* red = scr1 + 3 * D;                // nwarps, dalpha partials

    for (int t = tid; t < df; t += nt) {
        zv[t] = Z[(int64_t)v * df + t];
        gv[t] = G[(int64_t)v * df + t];
        accG[t] = T(0);
        accZ[t] = T(0);
    }
    for (int t = tid; t < 2 * K; t += nt) prv[t] = PR[(int64_t)v * 2 * K + t];
    for (int t = tid; t < K; t += nt) {
        dP[t] = T(0);
        dR[t] = T(0);
    }
    const T sv = s[v];
    const T al = alpha[0];

    const int64_t e0 = rowptr[v], ne = rowptr[v + 1] - e0;
    if (ne > 0) {  // preload the first edge into buffer 0
        const int u = col[e0];
        for (int t = tid; t < df; t += nt) {
            zu[t] = Z[(int64_t)u * df + t];
            gu[t] = G[(int64_t)u * df + t];
        }
        for (int t = tid; t < 2 * K; t += nt) pru[t] = PR[(int64_t)u * 2 * K + t];
    }
    __syncthreads();

    for (int64_t e = 0; e < ne; ++e) {
        const int b = wide ? (int)(e & 1) : 0;
        T* zuc = zu + b * df;
        T* guc = gu + b * df;
        T* pruc = pru + b * 2 * K;
        const int u = col[e0 + e];

        if (!wide && e > 0) {  // narrow: no prefetch warps, load in-loop
            for (int t = tid; t < df; t += nt) {
                zuc[t] = Z[(int64_t)u * df + t];
                guc[t] = G[(int64_t)u * df + t];
            }
            for (int t = tid; t < 2 * K; t += nt)
                pruc[t] = PR[(int64_t)u * 2 * K + t];
            __syncthreads();
        }

        // P1: the previous edge's tanh chain first (its th/dth are still live,
        // written by the same threads), then this edge's theta, then
        // Ce = dB_e^T + dB_r = al (z_u g_v^T + g_u z_v^T), one warp per entry,
        // lanes reducing over f with a fixed shuffle tree
        for (int t = tid; t < K; t += nt) {
            if (e > 0) {
                dP[t] += dthv[t] * (T(1) - thv[t] * thv[t]);
                dR[t] += dthu[t] * (T(1) - thu[t] * thu[t]);
            }
            thv[t] = dev_tanh(prv[t] + pruc[K + t]);
            thu[t] = dev_tanh(pruc[t] + prv[K + t]);
        }
        for (int idx = warp; idx < DD; idx += nwarps) {
            const int a = idx / D, bb = idx % D;
            T part = T(0);
            for (int j = lane; j < f; j += 32)
                part += zuc[a * f + j] * gv[bb * f + j] +
                        guc[a * f + j] * zv[bb * f + j];
            #pragma unroll
            for (int off = 16; off; off >>= 1)
                part += __shfl_down_sync(0xffffffffu, part, off);
            if (lane == 0) Ce[idx] = al * part;
        }
        __syncthreads();

        // P2: householder rebuild on warps 0/1; the message warps prefetch the
        // next edge into the other buffer, hiding the gather latency
        if (warp == 0 && lane < D) {
            householder_cols_stack<T, D>(thv, Qv, stackv, lane);
        } else if (warp == 1 && lane < D) {
            householder_cols_stack<T, D>(thu, Qu, stacku, lane);
        } else if (warp >= 2 && e + 1 < ne) {
            const int un = col[e0 + e + 1];
            T* zun = zu + (b ^ 1) * df;
            T* gun = gu + (b ^ 1) * df;
            T* prun = pru + (b ^ 1) * 2 * K;
            for (int t = tid - 64; t < df; t += nt - 64) {
                zun[t] = Z[(int64_t)un * df + t];
                gun[t] = G[(int64_t)un * df + t];
            }
            for (int t = tid - 64; t < 2 * K; t += nt - 64)
                prun[t] = PR[(int64_t)un * 2 * K + t];
        }
        __syncthreads();

        // P3: each warp produces only what it consumes, so one barrier suffices
        const T ssv = sv * s[u];
        if (warp == 0) {
            for (int t = lane; t < DD; t += 32) {  // dQ_e = ss Q_r Ce
                const int a = t / D, bb = t % D;
                T acc = T(0);
                #pragma unroll
                for (int l = 0; l < D; ++l) acc += Qu[a * D + l] * Ce[l * D + bb];
                dQv[t] = acc * ssv;
            }
            __syncwarp();
            householder_backward_cols<T, D>(thv, stackv, dQv, dthv, scr0, lane);
        } else if (warp == 1) {
            for (int t = lane; t < DD; t += 32) {  // dQ_r = ss Q_e Ce^T
                const int a = t / D, bb = t % D;
                T acc = T(0);
                #pragma unroll
                for (int l = 0; l < D; ++l) acc += Qv[a * D + l] * Ce[bb * D + l];
                dQu[t] = acc * ssv;
            }
            __syncwarp();
            householder_backward_cols<T, D>(thu, stacku, dQu, dthu, scr1, lane);
        } else {
            T* Bw = Bp + (warp - 2) * DD;          // B_e = ss Q_e^T Q_r, private copy
            for (int t = lane; t < DD; t += 32) {
                const int a = t / D, bb = t % D;
                T acc = T(0);
                #pragma unroll
                for (int l = 0; l < D; ++l) acc += Qv[l * D + a] * Qu[l * D + bb];
                Bw[t] = acc * ssv;
            }
            __syncwarp();
            for (int j = tid - 64; j < f; j += nt - 64) {
                #pragma unroll
                for (int a = 0; a < D; ++a) {
                    T mg = T(0), mz = T(0);
                    #pragma unroll
                    for (int bb = 0; bb < D; ++bb) {
                        mg += Bw[a * D + bb] * guc[bb * f + j];
                        mz += Bw[a * D + bb] * zuc[bb * f + j];
                    }
                    accG[a * f + j] += mg;
                    accZ[a * f + j] += mz;
                }
            }
        }
        __syncthreads();

        if (!wide) {  // nt == 64: no message warps, run the pass with all threads
            for (int t = tid; t < DD; t += nt) {
                const int a = t / D, bb = t % D;
                T acc = T(0);
                #pragma unroll
                for (int l = 0; l < D; ++l) acc += Qv[l * D + a] * Qu[l * D + bb];
                Bp[t] = acc * ssv;
            }
            __syncthreads();
            for (int j = tid; j < f; j += nt) {
                #pragma unroll
                for (int a = 0; a < D; ++a) {
                    T mg = T(0), mz = T(0);
                    #pragma unroll
                    for (int bb = 0; bb < D; ++bb) {
                        mg += Bp[a * D + bb] * guc[bb * f + j];
                        mz += Bp[a * D + bb] * zuc[bb * f + j];
                    }
                    accG[a * f + j] += mg;
                    accZ[a * f + j] += mz;
                }
            }
            __syncthreads();
        }
    }

    // tanh chain of the last edge (the loop folds it into the next P1)
    if (ne > 0) {
        for (int t = tid; t < K; t += nt) {
            dP[t] += dthv[t] * (T(1) - thv[t] * thv[t]);
            dR[t] += dthu[t] * (T(1) - thu[t] * thu[t]);
        }
    }
    __syncthreads();

    // per-node outputs, each written exactly once
    const T cv = c[v];
    for (int t = tid; t < df; t += nt)
        dZ[(int64_t)v * df + t] = (T(1) - al * cv) * gv[t] + al * accG[t];
    for (int t = tid; t < 2 * K; t += nt)
        dPR[(int64_t)v * 2 * K + t] = (t < K) ? dP[t] : dR[t - K];

    // dalpha_v = -<g_v, c_v z_v - accZ_v>: strided partials, shuffle tree per
    // warp, then a fixed serial sum over warps
    T part = T(0);
    for (int t = tid; t < df; t += nt) part += gv[t] * (accZ[t] - cv * zv[t]);
    for (int off = 16; off; off >>= 1)
        part += __shfl_down_sync(0xffffffffu, part, off);
    if (lane == 0) red[warp] = part;
    __syncthreads();
    if (tid == 0) {
        T acc = T(0);
        for (int w = 0; w < nwarps; ++w) acc += red[w];
        dAlpha[v] = acc;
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

namespace {

template <typename T, int D>
void launch_step_backward(const torch::Tensor& Z, const torch::Tensor& G,
                          const torch::Tensor& PR, torch::Tensor& dZ,
                          torch::Tensor& dPR, torch::Tensor& dAlpha,
                          const torch::Tensor& rowptr, const torch::Tensor& col,
                          const torch::Tensor& s, const torch::Tensor& c,
                          const torch::Tensor& alpha, int f) {
    const int64_t n = Z.size(0);
    const int df = D * f;
    // capped at 256 to match __launch_bounds__; strided loops cover df > nt
    int nt = std::max<int>({64, D * D, std::min<int>(df, 256)});
    nt = (nt + 31) / 32 * 32;
    const int nwarps = nt / 32;
    const int bp = (nt > 64) ? (nwarps - 2) : 1;  // private B copies
    // 8*df: zv gv accG accZ + double-buffered zu gu; 12*K: prv, double pru,
    // th/dth/dP/dR
    const size_t smem = (8 * df + (5 + bp + 2 * (D - 1)) * D * D +
                         12 * (D * (D - 1) / 2) + 6 * D + nwarps) * sizeof(T);

    auto kernel = sheaf_step_backward_kernel<T, D>;
    if (smem > 48 * 1024)
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             smem);
    kernel<<<(unsigned)n, nt, smem, at::cuda::getCurrentCUDAStream()>>>(
        Z.data_ptr<T>(), G.data_ptr<T>(), PR.data_ptr<T>(), dZ.data_ptr<T>(),
        dPR.data_ptr<T>(), dAlpha.data_ptr<T>(), rowptr.data_ptr<int64_t>(),
        col.data_ptr<int32_t>(), s.data_ptr<T>(), c.data_ptr<T>(),
        alpha.data_ptr<T>(), f);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void sheaf_step_backward(torch::Tensor Z, torch::Tensor G, torch::Tensor PR,
                         torch::Tensor dZ, torch::Tensor dPR, torch::Tensor dAlpha,
                         torch::Tensor rowptr, torch::Tensor col, torch::Tensor s,
                         torch::Tensor c, torch::Tensor alpha,
                         int64_t d, int64_t f, int64_t k) {
    // The wrapper allocates dZ, dPR and dAlpha immediately before this call and
    // derives PR, rowptr and col itself, so only the externally supplied state
    // and the two values the dispatch below depends on are worth checking.
    TORCH_CHECK(Z.is_cuda() && Z.is_contiguous(), "Z must be contiguous cuda");
    TORCH_CHECK(k == d * (d - 1) / 2, "k must be d*(d-1)/2");
    // The kernel is templated on d so the inner loops unroll, and the switch
    // below only instantiates d in [2, 12]; an unhandled d would fall through
    // it and leave the outputs uninitialised, so this bound is load bearing and
    // must agree with _FUSED_MAX_D in the python wrapper.
    TORCH_CHECK(d >= 2 && d <= 12, "fused backward supports d in [2, 12]");

#define SHEAF_BWD_CASE(D_)                                                     \
    case D_:                                                                   \
        launch_step_backward<scalar_t, D_>(Z, G, PR, dZ, dPR, dAlpha, rowptr,  \
                                           col, s, c, alpha, (int)f);          \
        break;
    AT_DISPATCH_FLOATING_TYPES(Z.scalar_type(), "sheaf_step_backward", [&] {
        switch (d) {
            SHEAF_BWD_CASE(2) SHEAF_BWD_CASE(3) SHEAF_BWD_CASE(4)
            SHEAF_BWD_CASE(5) SHEAF_BWD_CASE(6) SHEAF_BWD_CASE(7)
            SHEAF_BWD_CASE(8) SHEAF_BWD_CASE(9) SHEAF_BWD_CASE(10)
            SHEAF_BWD_CASE(11) SHEAF_BWD_CASE(12)
        }
    });
#undef SHEAF_BWD_CASE
}
