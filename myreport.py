"""Format an ncu report into the metrics the write-up needs.

Usage: python myreport.py reps/k2_bwd_g2_ncu.ncu-rep [--traffic-gb 22.0]

Prints duration, achieved DRAM traffic and throughput, cache hit rates,
occupancy, and the warp stall breakdown for every kernel in the report. With
--traffic-gb it also reconciles measured DRAM bytes against a hand estimate,
which is the check the write-up reports per kernel.
"""

import argparse
import csv
import io
import subprocess

NCU = '/usr/local/cuda/bin/ncu'

# metric -> label, in print order
SCALARS = [
    ('gpu__time_duration.sum', 'duration'),
    ('dram__bytes_read.sum', 'DRAM read'),
    ('dram__bytes_write.sum', 'DRAM write'),
    ('dram__bytes.sum.per_second', 'DRAM throughput'),
    ('dram__throughput.avg.pct_of_peak_sustained_elapsed', 'DRAM % of peak'),
    ('lts__t_sector_hit_rate.pct', 'L2 hit rate'),
    ('l1tex__t_sector_hit_rate.pct', 'L1/TEX hit rate'),
    ('sm__warps_active.avg.pct_of_peak_sustained_active', 'achieved occupancy'),
    ('sm__maximum_warps_avg_per_active_cycle', 'theoretical warps/SM'),
    ('launch__registers_per_thread', 'registers/thread'),
    ('launch__shared_mem_per_block_dynamic', 'dynamic smem/block'),
    ('sm__throughput.avg.pct_of_peak_sustained_elapsed', 'SM throughput'),
    ('smsp__inst_executed.sum', 'warp instructions'),
]

STALLS = [
    ('barrier', 'barrier'),
    ('long_scoreboard', 'long scoreboard (global/L2 latency)'),
    ('short_scoreboard', 'short scoreboard (shared mem latency)'),
    ('wait', 'wait (fixed-latency dependency)'),
    ('not_selected', 'not selected (another warp issued)'),
    ('math_pipe_throttle', 'math pipe throttle'),
    ('mio_throttle', 'mio throttle'),
    ('imc_miss', 'immediate constant miss'),
    ('drain', 'drain'),
    ('membar', 'membar'),
    ('lg_throttle', 'lg throttle'),
    ('dispatch_stall', 'dispatch stall'),
    ('sleeping', 'sleeping'),
    ('misc', 'misc'),
    ('no_instruction', 'no instruction (icache miss)'),
    ('selected', 'selected (issued)'),
]


def load(path):
    """Rows of (kernel name, {metric: (value, unit)}) from an ncu report."""
    out = subprocess.run([NCU, '--import', path, '--csv', '--page', 'raw'],
                         capture_output=True, text=True, check=True).stdout
    rows = list(csv.reader(io.StringIO(out)))
    hdr, units = rows[0], rows[1]
    return [(r[hdr.index('Kernel Name')],
             {h: (v, u) for h, u, v in zip(hdr, units, r)}) for r in rows[2:]]


def fnum(m, key):
    v = m.get(key, ('', ''))[0].replace(',', '')
    try:
        return float(v)
    except ValueError:
        return None


def report(name, m, traffic_gb):
    print(f"\n{name.split('(')[0]}")
    print('-' * 78)
    for key, label in SCALARS:
        if key in m and m[key][0]:
            print(f"  {label:<36} {m[key][0]:>16} {m[key][1]}")

    # measured DRAM traffic in GB, for the reconciliation against the estimate
    scale = {'Kbyte': 1e3, 'Mbyte': 1e6, 'Gbyte': 1e9, 'byte': 1.0}
    total = 0.0
    for key in ('dram__bytes_read.sum', 'dram__bytes_write.sum'):
        v, u = m.get(key, (None, None))
        if v:
            total += float(v.replace(',', '')) * scale.get(u, 1.0)
    if total:
        print(f"  {'DRAM total':<36} {total / 1e9:>16.2f} GB")
        if traffic_gb:
            err = (total / 1e9 - traffic_gb) / traffic_gb * 100
            print(f"  {'vs estimate':<36} {traffic_gb:>16.2f} GB "
                  f"({err:+.1f}%)")

    samples = {}
    for key, label in STALLS:
        v = fnum(m, f'smsp__pcsamp_warps_issue_stalled_{key}')
        if v:
            samples[label] = v
    if samples:
        tot = sum(samples.values())
        print(f"\n  warp state distribution ({tot / 1e6:.2f}M samples)")
        for label, v in sorted(samples.items(), key=lambda kv: -kv[1]):
            share = v / tot * 100
            if share >= 0.5:
                print(f"    {label:<44} {share:5.1f} %  {'#' * int(share / 2)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('report')
    p.add_argument('--traffic-gb', type=float, default=None,
                   help='hand estimate of DRAM traffic, for reconciliation')
    a = p.parse_args()
    for name, m in load(a.report):
        report(name, m, a.traffic_gb)


if __name__ == '__main__':
    main()
