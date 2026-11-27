# MP31 benchmarks

The dense FP16 GEMM benchmark compares TileLang with `torch.mm` at M=8192,
N=7168, and K=2048/4096/8192/16384. It uses 256 x 256 x 64 tiles, 512 threads,
three pipeline stages, and FP32 accumulation. Each case checks the output
before timing, using the develop benchmark tolerances (`rtol=atol=0.125`).

Run it on an otherwise idle MP31 GPU from the repository root:

```shell
python -m pytest -s --run-perf testing/musa/mp31/benchmark/test_dense_fp16_gemm.py
```

These performance cases are opt-in and remain separate from the aggregate
operator benchmark catalog in `cases.json`. They report latency and TFLOPS
without enforcing a hardware-dependent performance threshold.
