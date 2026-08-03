# Sheaf diffusion kernel task, code

The task description is in the PDF sent alongside this archive. This archive
holds the reference implementation and the benchmark harness.

| File | What it is |
|---|---|
| `reference.py` | Correct, slow PyTorch reference. The definition of correct. |
| `test_reference.py` | Sanity checks for the reference. Run once before starting. |
| `bench.py` | Correctness, gradients, determinism, memory caps, speed floors, timing |
| `test_harness.py` | Shows the harness accepts a reimplementation and rejects broken ones |

## Setup and run

```
pip install -r requirements.txt

python test_reference.py                        # verify the reference
python test_harness.py                          # CPU, about a minute
python bench.py --graph G1                      # time the baseline
python bench.py --impl mykernel --graph G1      # check and time a submission
python bench.py --impl mykernel --graph G1 --backward
```
