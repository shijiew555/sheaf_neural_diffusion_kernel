# Report - fused Hopper kernel for a neural sheaf diffusion layer

I built the submission in four kernels iteratively:
- Kernel 1 fuses the per-step pipeline of the forward pass into one CUDA kernel.
- Kernel 2 keeps kernel 1's forward and adds a fused, bitwise-deterministic backward pass; it is the complete submission.
- Kernel 3 is an optimized forward-only kernel.
- Kernel 4 is a warp-specialized forward built against the kernel 3 profile; it is the fastest forward path.

Each section below follows the same pattern.
I profiled the previous kernel, designed against what the profile showed, predicted the effect, and then measured it.
The appendix maps every quoted metric to a profile file under `reps/`.

## 1. Results

All gates pass at the benchmark configuration (d=4, f=32, T=8, fp32).
For scale, the reference needs 228 ms and 4.65 GiB for a G1 forward pass, and 569 ms and 42.6 GiB for G1 forward+backward.
It cannot run the G2 backward on an 80 GB card at all.

| config | kernel 2 | kernel 3 (fwd only) | kernel 4 (fwd only) | speed gate | peak mem / cap |
|---|---|---|---|---|---|
| G1 fwd | 60.6 ms, 3.8x | 27.2 ms, 8.4x | 12.0 ms, 19.1x | 3x PASS | 0.69 / 1.0 GiB PASS |
| G1 fwd+bwd | 160.2 ms, 3.6x | (delegates to kernel 2) | (delegates to kernel 2) | 2x PASS | 1.17 / 1.3 GiB PASS |
| G2 fwd | 455.9 ms, 4.2x | 187.8 ms, 10.2x | 76.9 ms, 25.0x | 3x PASS | 3.25 / 5.0 GiB PASS |
| G2 fwd+bwd | 1124.9 ms | - | - | none | 5.70 / 6.0 GiB PASS |
| G3 fwd | 2765 ms | 1102 ms | 409 ms | none | 13.3 / 20.0 GiB PASS |
| G3 fwd+bwd | 6611 ms | - | - | none | 23.2 / 26.0 GiB PASS |

Correctness passes on all five shape/dtype cases.
All six gradients match fp64 autograd within 4e-12 against the 1e-8 tolerance.
Two runs on identical inputs are bitwise equal, forward and backward, from G0 up to G3.

```bash
python bench.py --impl mykernel_2_simple_fusing_with_backward --graph G1|G2|G3 [--backward]
python bench.py --impl mykernel_3_unrolled_forward --graph G1|G2|G3
python bench.py --impl mykernel_4_warp_specialized_forward --graph G1|G2|G3
```

### Profiling the kernels

Every profile in this report was captured through `mybench.py` rather than `bench.py`.
It runs the same layer but prints nothing, wraps each iteration in NVTX ranges, and calls `cudaProfilerStart` only after two warmup iterations, so a capture sees steady state instead of first-call overhead.
It also compiles the kernels with `-lineinfo`, which is what lets ncu attribute its counters to CUDA C++ source lines rather than SASS alone.

```bash
export PATH="$HOME/venv/bin:$PATH"   # ninja, needed to JIT-compile the kernel

ncu --profile-from-start off -k sheaf_step_kernel --launch-count 1 \
    --set full --import-source yes -f -o reps/k3_2_fwd_g1_ncu_1 \
    python mybench.py --impl mykernel_3_unrolled_forward --graph G1

ncu --profile-from-start off -k sheaf_step_kernel --launch-count 1 \
    --set full --import-source yes -f -o reps/k3_2_fwd_g2_ncu_1 \
    python mybench.py --impl mykernel_3_unrolled_forward --graph G2

ncu-ui reps/k3_2_fwd_g2_ncu_1.ncu-rep
```

The kernel 4 reports were captured with the same two commands, with `--impl mykernel_4_warp_specialized_forward` and the output names `reps/k4_1_fwd_g1_ncu` and `reps/k4_1_fwd_g2_ncu`.

`--profile-from-start off` respects the driver's warmup, and `--launch-count 1` profiles a single diffusion step out of the eight, which is enough because the steps are identical.
`--set full` is what pulls in the source-counter section that fills the per-line instruction, sampling, and memory columns, and `--import-source yes` embeds the source in the report so those columns stay readable if the extension cache is cleared.
In `ncu-ui`, open the Source page and choose Source, SASS, or Source and SASS from the view dropdown.
The file shown is the `cuda.cu` that `load_inline` generates, which is `mykernel_3_unrolled_forward.cuh` verbatim after three `#include` lines, so line N of the `.cuh` appears as line N+3.

I decided to use **CUDA** to build the kernels. The unit of work here is one edge visit: a few 4x4 matrices built and consumed in shared memory, with different warps doing different jobs.
These tiles are far below the block sizes Triton compiles well.
More importantly, the changes that ended up mattering most (register caps, d-templated unrolling, warp-level phase assignment) are exactly the controls that Triton hides.
The kernels are CUDA C++, JIT-compiled through `torch.utils.cpp_extension.load_inline`.

## 2. Handling of Determinism and Degree Distribution

### Determinism

The harness runs the layer twice on identical inputs and requires bitwise equal results in both directions.
The reference itself fails this check, because `index_add_` accumulates edge messages with atomics in scheduling order.
So I ruled out atomics and `index_add_` entirely and made every reduction run in a fixed order:

- The edge list arrives sorted by source node, so each node owns a contiguous segment of it. One thread block accumulates that segment sequentially, and each output element has exactly one writer.
- In the backward pass, each per-edge gradient is recomputed independently by both endpoint blocks instead of computed once and scattered. No block ever writes into another block's output.
- Parameter gradients reduce through cuBLAS GEMMs in a fixed step order.

These patterns cost nothing measurable in speed, and they are why every determinism check in the results table passes.

### The degree distribution

The graphs are power-law.
On G3 the mean degree is 26 but the maximum is 2,000, and the 15,535 highest-degree nodes (0.4% of 4M) hold 15.9% of all edges.
With one block per node, a degree-2,000 node makes one block run 77x longer than average, so before designing around the skew I measured what it costs.

It costs nothing detectable.
Forward throughput per edge is flat to rising as the graphs grow: 0.27, 0.30, 0.30 G edge-steps/s across G1/G2/G3 for kernel 2, 0.60, 0.72, 0.76 for kernel 3, and 1.37, 1.75, 2.04 for kernel 4.

The reason is that the grid is far larger than the machine.
G3 launches 4M blocks onto roughly 1,000 concurrent block slots, so each slot processes about 99,000 edge visits over the run.
Even the longest block, 2,000 visits, is 2% of that.
The straggler finishes long before the machine drains.

I therefore shipped no load balancing.
That decision would flip once a hub approached the ~100,000-visit per-slot workload, because only then would splitting its segment be worth putting a cross-block reduction on the critical path of the determinism guarantee.

## 3. Hopper features

For each feature the task names, a measurement or the arithmetic that ruled it out.

| feature | verdict | reason |
|---|---|---|
| WGMMA | not used | WGMMA is warpgroup-scoped: 128 threads cooperate on a single tile of at least 64 rows. My unit of work is one edge, whose products are 4x4 by 4x32, so 60 of the 64 rows would be padding. Reaching 64 real rows means batching edges into one tile, which requires the edge-major layout that the memory caps rule out, at 8 GiB of per-edge state on G2 against a 5 GiB budget. Even if it fit, floating-point math is only 5.6% of my thread instructions, and the fp64 gradient tolerance rules out reduced-precision inputs. |
| TMA | used in kernel 4 | Not for copy overlap: the kernel 3 gather was already coalesced and memory latency only its third-ranked stall. Its value here is eliminating per-thread address arithmetic, the busiest pipeline in the kernel 3 profile, and kernel 4's producer warp issues one `cp.async.bulk` per edge for exactly that (section 8). |
| async copy pipeline | measured twice, opposite verdicts | I built the equivalent by hand in the backward: warps prefetch the next edge into a double buffer, cutting barriers from 5 to 3 per edge. G1 fwd+bwd was 338 ms before and 338 ms after, because that kernel was issue bound. Kernel 4's producer-consumer ring is the same idea and does win, but only as part of removing the instructions themselves (section 8). |
| thread block clusters / DSMEM | not used | Two blocks share an expected deg²/n = 3e-4 common neighbours on G2, so there is nothing to share, and section 2 measured the hub tail at 2% of the drain, so there is nothing worth splitting. |
| L2 residency control | not used | The 9.83 MB persisting window covers the 19,200 hottest nodes, which receive 29.2% of G2 gathers. But my kernels run at 5-11% of DRAM bandwidth, so saving traffic cannot make them faster. |

## 4. Baseline: profiling the reference

Before writing any kernel I profiled the reference on G2 with nsys, wrapping each algorithm stage in an NVTX range (`reps/naive_g2_t1.nsys-rep`).

- Per-edge work is everything. The diffusion operator takes 47.8% of a step's GPU time, the Householder construction 34.3%, the edge MLP 17.4%. The once-per-layer stages are under 1%.
- The GPU is idle for only 2.5 ms of a 250 ms step. Launch overhead is negligible, so fusion had to be justified by memory traffic.

The traffic case was strong.
The reference materialises every per-edge intermediate in DRAM, roughly 117 GB per step on G2.
What a step fundamentally has to touch is an order of magnitude smaller.
I quantified that next.

## 5. Kernel 1: the fused forward

### Design

Kernel 1 fuses stages 2 through 5 (edge MLP, orthogonal map, diffusion operator, Euler update) into one CUDA kernel per diffusion step.
No per-edge value ever reaches DRAM.
Dense mixing and the residual stay in pytorch, since the baseline showed them under 1% of the time.

One identity does most of the work.
The edge MLP `tanh(W_phi [z_v; z_u])` splits into `tanh(W_L z_v + W_R z_u)`.
Each node is therefore projected once per step by a single cuBLAS GEMM, and the kernel finishes each edge with an add and a tanh.
The reverse orientation comes from the same projections, so the `rev` permutation is never read.

| level | mapping |
|---|---|
| grid | one thread block per node, walking the node's sorted edge segment one edge at a time |
| block | 128 threads cooperate on one edge visit: gather the neighbour block, accumulate messages, write the Euler update |
| warps | warp 0 builds Q for one edge orientation, warp 1 for the other, one lane per Householder column |
| shared memory | all per-edge state: z_v, z_u, the accumulator, both Q matrices, B, theta (about 1.9 KB) |

### What one step must move, derived before coding

I counted the compulsory DRAM traffic of a fused step on G2 (1M nodes, 16.85M directed edges), assuming the neighbour gather gets no cache reuse.
That assumption was deliberate: the state Z is 512 MB against a 50 MB L2, and the neighbour indices are near random.

The gather dominates at 8.6 GB (16.85M edges x 512 B per feature block).
Reading and writing each node's own state adds 1.5 GB, and the projections and indices add the rest.
The total is 11.1 GB per step, against roughly 117 GB for the reference.

The same accounting gives each stage's arithmetic intensity, and the stages differ:

| stage | traffic | intensity |
|---|---|---|
| edge MLP | 1.4 GB | 2.5 flop/B |
| orthogonal map | none (entirely on-chip) | n/a, the fusion payoff |
| diffusion operator | 9.2 GB | 2.1 flop/B |
| Euler update | 0.5 GB | 1.0 flop/B |

The step as a whole executes 28.3 GFLOP over 11.1 GB, an intensity of 2.5 flop/B against the H100 ridge point of 20 (66.9 FP32 TFLOPS over 3.35 TB/s).
Every DRAM-touching stage sits on the memory-bound side.
At full bandwidth the step would take 3.3 ms.
I flagged one risk in advance: a block that walks its edges serially might not keep enough loads in flight to reach bandwidth, leaving the kernel latency bound instead.

### Results and reconciliation

Kernel 1 passed all gates: 455.6 ms on G2, 4.2x over the reference, at 3.24 GiB peak against the reference's 36.8 GiB.
nsys put 450 of those 456 ms in the fused kernel, 56.3 ms per step (`reps/k1_g2_t8.nsys-rep`).

Traffic reconciled cleanly.
I predicted 11.1 GB per step; ncu measured 9.46 GB, a gap of -14.8% (`reps/k2_fwd_g2_ncu.ncu-rep`, which profiles this same forward kernel).
The cause is the zero-reuse assumption.
ncu reports a 21.8% L2 hit rate, which is the reuse high-degree nodes provide by appearing in many edge lists, and scaling the gather term by it reproduces the measured number.

Time did not reconcile.
56.3 ms per step is 17x the bandwidth floor; the kernel reads DRAM at 168 GB/s, 5% of peak.
The flagged risk is exactly what happened, and the counters say why.

Warps spend 48.1% of their sampled time waiting at block barriers.
There are five `__syncthreads()` per edge, and in four of the five phases fewer than 16 of the 128 threads have work.
The kernel also uses 64 registers per thread, which caps residency at 8 of 16 blocks per SM, so too few other warps exist to hide the waiting.

That profile became the work list for kernel 3.
The assignment's next stage, the backward pass, came first.

## 6. Kernel 2: the fused deterministic backward

### Design

Kernel 2 wraps the layer in a `torch.autograd.Function`.
Its forward is kernel 1 unchanged; its backward runs one fused kernel per step with the same block-per-node walk.

The mathematical key is a symmetry of the transport maps: the map on an edge is the transpose of the map on its reverse edge.
Because of it, the gradient flowing back through the diffusion operator is itself a message pass over the same sorted edge segments.
Every per-edge gradient depends only on the edge's two endpoint blocks.

Each block recomputes its own per-edge quantities and accumulates in fixed order, which is what keeps the backward bitwise deterministic.
The Householder chain is differentiated on chip without storing intermediates, since reflections are involutions and reapplying one recovers the previous partial product.

I first wrote the whole backward in plain vectorized pytorch inside the same autograd.Function and validated all six gradients against autograd.
Only then did I fuse it.
The plain version stays in the file as the readable definition of the math and the fallback for d > 12.

Memory forced the checkpointing choice.
One step state is 512 MB on G2, so storing all 7 interior states (3.5 GiB) would blow the 6.0 GiB cap.

I checkpoint every second state and recompute the others with one extra forward step each, storing 2.0 GiB.
The endpoints are never stored: Z_0 is recomputable from X, and the final state is recoverable from X and the output.
The recompute costs 3 extra forward steps per backward, which the timing gate absorbed.

### Estimation

Counting as before, the backward kernel must move about 19.8 GB per step on G2, twice the forward, because each edge visit streams both the neighbour's state and the neighbour's gradient.
Intensity stays near 5 flop/B, still left of the ridge, with a 6 ms bandwidth floor.
I expected it to inherit the forward's latency-bound behaviour at roughly 2x the forward's step time.

### Getting through the gates, profile by profile

The first working version failed both G1 gates.
It allocated 2.03 GiB against the 1.3 GiB cap, and after the checkpointing fixes brought memory to 1.17 GiB, the time was 546 ms, 1.0x against the required 2x.
Three profiling rounds fixed the speed.

1. ncu showed 167 registers per thread, which allowed only 3 resident blocks per SM: 18.6% occupancy, DRAM at 0.7% of peak (`reps/k2_bwd_g1_ncu.ncu-rep`). A serial walk with nothing to hide its load latency. Forcing 32 registers with `__launch_bounds__(256, 8)` raised occupancy to 93.6% and cut the time to 327 ms (`reps/k2_bwd_g1_ncu2.ncu-rep`).
2. The new top stall was the block barrier, so I cut barriers from 5 to 3 per edge with double-buffered prefetching. The time did not move. The lesson: at high occupancy, a warp waiting at a barrier no longer wastes hardware, because other resident warps fill the issue slots.
3. Rereading the same profile with that lesson, the real limit was instruction count: about 7,000 warp instructions per edge, mostly loop overhead and integer division on runtime-valued d and f. I templated the kernel on d (a switch dispatches d = 2..12), so every inner loop unrolls and the index arithmetic folds into constants. The backward kernel went from ~28 to ~9 ms per step, and the G1 total to 160 ms, 3.6x, passing the gate.

### The shipped kernels on G2

The counters below come from ncu, one launch of each kernel on G2 (`reps/k2_fwd_g2_ncu.ncu-rep` and `reps/k2_bwd_g2_ncu.ncu-rep`).
The step times come from nsys instead (`reps/k2_g2_bwd.nsys-rep`), because ncu replays each kernel to collect its counters and the durations it reports are not wall-clock time.

| metric | forward | backward |
|---|---|---|
| step time | 56.3 ms | 60.5 ms |
| DRAM read + write | 8.95 + 0.52 GB | 18.69 + 5.56 GB |
| DRAM throughput | 168 GB/s (5.0% of peak) | 401 GB/s (12.0%) |
| L2 hit rate | 21.8% | 57.3% |
| achieved occupancy | 49.2% (64 registers) | 96.6% (32 registers) |
| issue-slot utilization | 50.6% | 76.9% |
| top warp stalls | barrier 48.1%, memory latency 15.7% | barrier 31.5%, not-selected 15.7% |

The backward measured 24.25 GB against the 19.8 GB estimate, +22.5%, which needed accounting.
The excess is register spilling, not algorithm.
The global store counters show exactly the six stores per block the model predicts, while the spill counters show 442M spill instructions producing about 5 GB of extra local-memory writes.
Net of spills, the traffic is 19.25 GB, -2.8% from the estimate; the spill-free forward is the control that validates the counting.

The spilling itself is a trade I measured.
It is the price of forcing 32 registers, and the configurations without spills (42 and 64 registers) were slower because they gave up occupancy.

## 7. Kernel 3: the unrolled forward

### What the forward profile said

Per directed edge, the forward kernel issued 1,700 warp instructions (`reps/k2_fwd_g2_ncu.ncu-rep`).
The floating-point work an edge requires is 1,520 thread-level operations, which perfectly packed warps would execute as 48 warp instructions.
So about 97% of the instruction stream was overhead.

Branches alone were 231 per edge, because every loop bound was a runtime value of d or f, and the innermost loop did two integer divisions per thread.
Occupancy still sat at the 50% register cap described in section 5.

Both problems had already been solved once on the backward, so I had measured expectations rather than hopes.

- **Change 1: template on d and remove the divisions.** The same fix as backward round 3, worth 3.1x there. The kernel dispatches over compile-time d (2..16, runtime-d kept as fallback), and the message loop maps a warp to a matrix row and a lane to a feature column, eliminating both divisions.
- **Change 2: cap registers at 32 with `__launch_bounds__(256, 8)`.** The same fix as backward round 1, worth 1.67x there, doubling residency to 16 blocks per SM. More resident warps also attack the barrier stalls directly, since a waiting warp only wastes hardware when no other warp is ready.

Both changes preserve the order of every floating-point sum.
I therefore required the new kernel's output to be bitwise equal to kernel 2's, which turns correctness verification into a `torch.equal` check.
I predicted 2.5-3x combined (the two precedents overlap) and no change in DRAM traffic, since neither change touches what is loaded or stored.

One more change was on the table: giving each warp its own edge, eliminating block barriers altogether.
I wrote down a decision rule for it in advance.
Build it only if, after change 2, barrier stalls stayed above 30% of samples while issue utilization stayed under 60%; that is, only if barriers were still wasting hardware.

### Results and reconciliation

| build | G2 fwd total | warp inst/edge | occupancy | DRAM/step |
|---|---|---|---|---|
| kernel 2 forward | 455.9 ms | 1,700 | 49.2% | 9.46 GB |
| + templating (`reps/k3_1_fwd_g2_ncu.ncu-rep`) | 278.1 ms | 867 | 49.1% | 9.46 GB |
| + register cap (`reps/k3_2_fwd_g2_ncu.ncu-rep`) | 187.8 ms | 971 | 96.3% | 9.89 GB |

Templating gave 1.64x and left DRAM traffic unchanged to the byte, at the same 21.8% L2 hit rate.
The register cap gave a further 1.48x.
I also tried 42 registers (12 blocks per SM), measured it slower on both graphs (216.9 ms on G2), and kept full residency.

The cap reintroduced spilling: 113M spill instructions.
That explains the instruction count rising from 867 to 971, and it explains the traffic rising to 9.89 GB, since the store counters still show exactly one output write per node.
Against the pre-code 11.15 GB estimate the final traffic reconciles at -11.3%.

The combined 2.43x lands at the bottom of the predicted range, with 22.8 ms per step on G2 (`reps/k3_g2_fwd.nsys-rep`).
The decision rule came out against the warp-per-edge restructure.
Barrier samples stayed high at 45.1%, but issue utilization reached 71.3%, within four points of the issue-bound backward.
The remaining barrier time belongs to warps with other work queued behind them, the situation in which backward round 2 already measured that removing barriers changes nothing, so I did not build it.

The bitwise requirement held everywhere I checked: kernel 3 is `torch.equal` to kernel 2 on G1 (fp32 and fp64), G2, G3, and the off-benchmark shapes.
One regression surfaced later, while testing kernel 4's fallback path: the register cap's 256-thread launch bound broke the d > 16 fallback, whose launcher still asked for d*d threads.
Every stage loop is strided, so the fix was dropping the d*d term from the thread count; the benchmark shapes launch identically, and the runtime-d fallback at d=20 matches the reference at 3.5e-15.

## 8. Kernel 4: the warp-specialized forward
Kernel 4 keeps kernel 3's node-major walk and changes who does the work inside it.
16 edges are processed as a batch so that every thread has an edge to work on, and a dedicated producer warp stages neighbor blocks over TMA while the other 4 warps compute.
Instructions per edge fall from 971 to 401, which is 2.44x over kernel 3 on G2 and 25.0x over the reference.
This section was written as a design against the kernel 3 profile before the kernel existed, so the prediction and the measurement appear side by side below.

### The bottleneck, and how to reproduce the diagnosis

Kernel 3 is bound by instruction issue, not by memory.
The Details page of `reps/k3_2_fwd_g2_ncu_1.ncu-rep` in `ncu-ui` gives the whole diagnosis.
Compute (SM) throughput is 71.1% against Memory at 35.2%, achieved occupancy is 96.2% of the theoretical 100%, FP32 runs at 3% of peak, and the busiest pipeline is ALU at 41.2%.
Occupancy is exhausted and the busiest pipeline is integer arithmetic, so the only lever left is issuing fewer instructions per edge.

The same page carries ncu's own findings, each naming a cause and estimating its cost.

| ncu finding on the Details page | measured value | cause in kernel 3 |
|---|---|---|
| barrier stalls, est. speedup 41.8% | 8.7 of the 20.7 cycles between issued instructions are spent at block barriers | five stages per edge, each ending in `__syncthreads` |
| thread divergence, est. speedup 26.4% | 21.2 of 32 threads active per warp | the theta, Q and B stages run on 6, 8 and 16 of the 128 threads |
| uncoalesced global loads, est. speedup 8.2% | 24.5 of 32 bytes per fetched sector are used | each thread computes its own gather address and loads 4 bytes |

The estimates overlap and cannot be added; I read them as a ranking.
The first two share one root cause: per-edge work is split into stages too small to fill the block.

### Design

Two changes to the kernel 3 walk. The node-major mapping, the fixed edge order, and the one-writer rule stay, so determinism is preserved and the output should stay bitwise equal to kernel 3.

The first change batches the small stages.
Instead of five stages per edge, the block builds theta, Q and B for 16 edges at once, 8 threads per edge.
All 128 consumer threads are busy, and one barrier per batch replaces five per edge.
That is the fix for both the divergence finding and the barrier finding.

The second change moves the gather to a producer warp using TMA.
One `cp.async.bulk` per edge copies the neighbour block `z_u` into shared memory, replacing the per-thread address arithmetic that makes ALU the busiest pipeline.
Because the consumers work in 16-edge batches, the natural prefetch unit is the batch: the ring is two slots of one batch each, and the producer stages batch b+1 while the consumers process batch b.
Each slot carries one full mbarrier (armed by the producer, byte count carried by the TMA completions) and one empty mbarrier (armed by the consumers when the slot is free to overwrite).

| level | mapping |
|---|---|
| grid | one block per node, walking its sorted edge segment, unchanged from kernel 3 |
| block | 160 threads: 4 consumer warps plus 1 producer warp, and a two-slot ring of 16-edge batches in shared memory (22.5 KB at the benchmark shape) |
| producer warp | per batch, lanes 0-15 each issue the TMA copy of one edge's `z_u` and plain-load `PR_u` and `s_u`, then all lanes arrive on the slot's full mbarrier |
| consumer group (8 threads) | builds theta, Q and B for one of the 16 edges, separated by warp-level syncs; two block-level consumer barriers per batch replace kernel 3's five per edge |
| thread (lane j of consumer warp w) | holds accumulator element (w, j) in a register across the whole segment, adds 4 FMAs per edge into it, and writes that one output element at the end |

Shapes outside the register tile or the TMA alignment fall back to kernel 3 in the wrapper: d outside 2..16, f above 128, or d*f not a multiple of TMA's 16-byte granule.
The contract therefore stays unrestricted.

### Estimation

DRAM traffic does not change, because the design loads and stores exactly what kernel 3 does.
I predict the measured 9.89 GB per step on G2, minus whatever spill traffic disappears when the accumulator moves to registers.

The instruction count is the target, and each saving below maps to one opcode class in the kernel 3 histogram.
Batching the small stages recovers the ~180 instructions per edge issued to idle lanes, and dropping the per-edge barriers saves the ~113 of BAR, BSSY and BSYNC.
The TMA gather removes most of the ~120 of loads plus address arithmetic, and register accumulation removes ~50 of shared-memory round trips.
That puts the target near 300-400 instructions per edge against kernel 3's 971, so 2.5-3x, roughly 8 ms per step and 70-80 ms for the G2 forward.

At 8 ms per step the kernel would move 9.9 GB at 1.2 TB/s, 37% of peak DRAM bandwidth.
So this design is likely the last instruction-bound step: the next one would run into the memory roof that every kernel so far has sat far below.

Two risks are known in advance.
The lane-per-feature-column mapping assumes f = 32, so the off-benchmark shapes need a second mapping, in the same way kernel 3 templates on d.
And the producer-consumer ring adds the one kind of synchronisation this codebase has none of, so the bitwise-equality check against kernel 3 is the gate the first working version has to pass.

### Results and reconciliation

Both risks resolved cleanly.
The register accumulator is tiled to cover f up to 128, with everything else falling back to kernel 3.
And the first working ring already passed the bitwise gate: kernel 4 is `torch.equal` to kernel 3 on G0 (all shape and dtype cases), on G1 in fp32 and fp64, and on G2.
The bench results are 12.0 ms on G1, 76.9 ms on G2 and 409 ms on G3, so 2.27x, 2.44x and 2.69x over kernel 3, at unchanged peak memory.

Every prediction of the estimation section reconciles within 15% of its measurement, category by category.

| quantity, G2 | estimated | measured | gap |
|---|---|---|---|
| DRAM per step | 9.89 GB minus spill traffic | 9.57 GB (`reps/k4_1_fwd_g2_ncu.ncu-rep`) | -3.3% |
| warp instructions per edge | 300-400 | 401 | at the band's top |
| step time | ~8 ms | 8.92 ms (`reps/k4_g2_fwd.nsys-rep`) | +11% |
| G2 forward total | 70-80 ms | 76.9 ms | in range |
| speedup over kernel 3 | 2.5-3x | 2.44x | -2% vs the band's bottom |
| speedup over the reference | 25.5-30x | 25.0x | -2% vs the band's bottom |
| DRAM bandwidth at step time | 1.2 TB/s, 37% of peak | 1.07 TB/s, 32% | -11% |

The three profiler findings the design targeted all moved the way the design intended.
Barrier stalls fell from 45.1% of samples to 15.0%, and average active threads per instruction rose from 21.2 to 26.5.
The spill traffic behind the uncoalesced-local finding fell from 113M to 13.5M instructions, which is why DRAM lands under the kernel 3 figure.
The trade the ring buys this with is occupancy: 22.5 KB of shared memory caps residency at 9 blocks of 5 warps per SM, and achieved occupancy drops from kernel 3's 96% to 63%.

The profile also confirms the closing prediction: the top stall is now the long scoreboard at 33.3% of samples, i.e. global memory latency, with issue still 76.7% busy and ALU still the busiest pipeline at 42.8%.
The kernel has reached the transition this section predicted, where the next factor of two would have to come from the memory system rather than from the instruction stream.

The table gives, for every kernel I ship, the arithmetic intensity it achieves, its side of the 20 flop/B ridge point, and where the profiler says it actually sits.
Intensities are measured flops over measured DRAM bytes; the G1 flop count is the G2 measurement scaled by edge count.

| kernel | graph | intensity | side of ridge | achieved DRAM | achieved FP32 | limiter the profiler names |
|---|---|---|---|---|---|---|
| fused forward (kernels 1, 2) | G2 | 45.6 GFLOP / 9.46 GB = 4.8 flop/B | memory bound | 168 GB/s, 5.0% | 0.50 TFLOP/s, 0.8% | barrier latency at register-capped occupancy |
| fused backward (kernel 2) | G2 | 105 GFLOP / 19.25 GB = 5.5 flop/B | memory bound | 401 GB/s, 12.0% | 1.73 TFLOP/s, 2.6% | instruction issue, 74.9% of peak |
| unrolled forward (kernel 3) | G2 | 45.6 GFLOP / 9.89 GB = 4.6 flop/B | memory bound | 366 GB/s, 10.9% | 2.0 TFLOP/s, 3.0% | instruction issue, 68.7% of peak |
| unrolled forward (kernel 3) | G1 | ~5.5 GFLOP / 0.86 GB = ~6.4 flop/B | memory bound | 221 GB/s, 6.6% | ~3% | same, at 62.5% issue and 88.6% occupancy |
| warp-specialized forward (kernel 4) | G2 | 45.6 GFLOP / 9.57 GB = 4.8 flop/B | memory bound | 902 GB/s, 26.9% | 5.1 TFLOP/s, 7.6% | issue at 76.7%, with memory latency now the top stall |

Three observations, one per axis the task asks about.

Between stages: the section 5 table shows the DRAM-touching stages at 1.0 to 2.5 flop/B while the orthogonal map runs entirely on chip.
Fusing is what moved the most arithmetic-heavy stage off the roofline's memory axis altogether.

Between directions: the backward does 2.3x the forward's measured flops over 2x the bytes, so intensity barely moves (5.5 against 4.8 flop/B) and both sit left of the ridge.

Between graphs: on G1 the state is 102 MB, close enough to the 50 MB L2 that the hit rate rises from 30.9% to 54.3%.
Per-step traffic falls from 9.89 to 0.86 GB, raising intensity without changing the limiter.

The consistent finding is that the roofline's nominal verdict, memory bound, is not what limited these kernels for most of their history.
The forward started barrier bound, and the backward and kernel 3 sit against instruction issue, at 2 to 3 useful flops per warp instruction.
Kernel 4 spent that headroom down from 971 to 401 instructions per edge and is the first kernel where the profiler's top stall is the memory system itself.
At 32% of DRAM bandwidth over a scattered gather, the remaining instruction gap (~8x to the arithmetic minimum of 48) would return well under 2x, so this is where I stopped.

## Appendix: profile artifacts

ncu timings are replay timings; all times quoted as results come from `bench.py` or nsys.

| file | what it evidences |
|---|---|
| `reps/naive_g2_t1.nsys-rep` | reference stage breakdown on G2 (section 4) |
| `reps/k1_g2_t8.nsys-rep` | kernel 1 timed path, 56.3 ms/step (section 5) |
| `reps/k2_fwd_g2_ncu.ncu-rep` | forward step kernel on G2, all forward counters (sections 5-7, 9) |
| `reps/k2_bwd_g1_ncu.ncu-rep`, `..._ncu2` | backward on G1 before/after the register fix (section 6) |
| `reps/k2_bwd_g2_ncu.ncu-rep`, `reps/k2_g2_bwd.nsys-rep` | backward on G2, counters and step times (sections 6, 9) |
| `reps/k3_1_fwd_g2_ncu.ncu-rep`, `reps/k3_2_fwd_g2_ncu.ncu-rep` | kernel 3 after each change on G2 (sections 7, 9) |
| `reps/k3_2_fwd_g1_ncu.ncu-rep`, `reps/k3_g2_fwd.nsys-rep` | kernel 3 on G1; G2 step time (sections 7, 9) |
| `reps/k3_2_fwd_g1_ncu_1.ncu-rep`, `reps/k3_2_fwd_g2_ncu_1.ncu-rep` | the same kernel 3 forward step recaptured with `--set full` and `-lineinfo`: the source and SASS views, and the Details-page findings behind the kernel 4 design (sections 1, 8) |
| `reps/k4_1_fwd_g1_ncu.ncu-rep`, `reps/k4_1_fwd_g2_ncu.ncu-rep` | kernel 4 forward step counters on G1 and G2 (sections 8, 9) |
| `reps/k4_g2_fwd.nsys-rep` | kernel 4 G2 step time, 8.92 ms (section 8) |
