# CPU QIP readout

This module benchmarks the CVPR 2024 quantum inner product simulator on precomputed, normalized inner products. It includes [Hao Xiong’s original C++ source at commit 6cddc89](https://github.com/ShawXh/qip_cvpr24/tree/6cddc89e0cc343dd4f650fc5bf965025539cd985) and the [upstream MIT license](reference/qip_cvpr24/LICENSE). The build checks the pinned source SHA-256 before generating a separate optimized extension.

The optimized version evaluates a geometric sum in closed form and reads contiguous CPU float32 tensors directly. Evaluating one candidate phase probability takes constant time. Sampling may still visit several phases. Both versions modify their input in place and run without OpenMP because the upstream random generator is shared.

## Archived experiment

The [original measurements](results/qip_bench.json) used macOS arm64, Python 3.12.12 and PyTorch 2.8.0 on one CPU thread. Each timed call processed 16,384 inputs. At 8 bits and three shots with mode aggregation, the median over five trials fell from 69.903 to 2.613 ms (26.75×). Across 12 configurations, all 988,944 sampled values matched bit for bit and the next random draws agreed. These checks cover the recorded inputs and seeds. The timer excludes dot products, input cloning, seeding, sparse selection and LLM decoding. The GPU index sampler has a separate implementation.

Check the archived file hashes and timing arithmetic from this directory using only Python’s standard library.

```sh
python3 scripts/verify_record.py
```

## Run a fresh benchmark

Use a C++17 compiler and a dedicated local virtual environment. From this directory on macOS arm64, run the commands below.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.8.0 numpy==2.5.5 setuptools
.venv/bin/python scripts/build_qip.py
.venv/bin/python scripts/check_qip.py
```

The extensions stay inside `.venv/qip_build/`. The benchmark writes `results/qip_bench.local.json` separately from the archived record. Other hardware and toolchains may produce different timings and rounding.
