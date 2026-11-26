"""MUSA implicit RNG state, lexical lifetime, and direct public-SDK oracles."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm


_TARGET = {"kind": "musa", "arch": "mp_31"}
_GENERATORS = ["murandStatePhilox4_32_10_t", "murandStateMRG32k3a_t", "murandStateXORWOW_t"]
_KINDS = ["uint32", "uniform32", "uniform64", "normal32", "normal64"]


@tilelang.testing.requires_musa
@pytest.mark.parametrize("seed,generator", [(42, "curandStateMRG32k3a_t"), (123, "curandStatePhilox4_32_10_t"), (0, "curandStateXORWOW_t")])
def test_rng_mixed_distributions(seed, generator):
    public_generator = generator.replace("curand", "murand")
    prelude = f"""
#include <murand_kernel.h>
__device__ __forceinline__ void mixed_rng_reference(
    unsigned int *a, float *b, double *c, float *d, double *e, unsigned long long off) {{
  {public_generator} state;
  murand_init({seed}, 0, off, &state);
  for (int i = 0; i < 8; ++i) a[i] = murand(&state);
  for (int i = 0; i < 8; ++i) b[i] = murand_uniform(&state);
  for (int i = 0; i < 8; ++i) c[i] = murand_uniform_double(&state);
  for (int i = 0; i < 8; ++i) d[i] = murand_normal(&state);
  for (int i = 0; i < 8; ++i) e[i] = murand_normal_double(&state);
}}
"""

    @T.prim_func
    def kernel(
        A: T.Tensor((64,), T.uint32),
        B: T.Tensor((64,), T.float32),
        C: T.Tensor((64,), T.float64),
        D: T.Tensor((64,), T.float32),
        E: T.Tensor((64,), T.float64),
        RA: T.Tensor((64,), T.uint32),
        RB: T.Tensor((64,), T.float32),
        RC: T.Tensor((64,), T.float64),
        RD: T.Tensor((64,), T.float32),
        RE: T.Tensor((64,), T.float64),
    ):
        with T.Kernel(8, threads=1) as bx:
            T.import_source(prelude)
            T.rng_init(seed, 0, bx * 8, generator=generator)
            for i, j in T.Parallel(1, 8):
                A[(bx + i) * 8 + j] = T.rng_rand()
            for i, j in T.Parallel(1, 8):
                B[(bx + i) * 8 + j] = T.rng_rand_float()
            for i, j in T.Parallel(1, 8):
                C[(bx + i) * 8 + j] = T.rng_rand_float(bit=64)
            for i, j in T.Parallel(1, 8):
                D[(bx + i) * 8 + j] = T.rng_rand_float(dist="normal")
            for i, j in T.Parallel(1, 8):
                E[(bx + i) * 8 + j] = T.rng_rand_float(bit=64, dist="normal")
            T.call_extern(
                "void",
                "mixed_rng_reference",
                T.address_of(RA[bx * 8]),
                T.address_of(RB[bx * 8]),
                T.address_of(RC[bx * 8]),
                T.address_of(RD[bx * 8]),
                T.address_of(RE[bx * 8]),
                bx * 8,
            )

    compiled = tilelang.compile(kernel, target="musa", out_idx=list(range(10)))
    output = compiled()
    for actual, expected in zip(output[:5], output[5:]):
        _assert_bits(actual, expected)


def _draw(kind):
    return T.rng_rand() if kind == "uint32" else T.rng_rand_float(bit=int(kind[-2:]), dist=kind[:-2])


@tilelang.testing.requires_musa
@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("lanes", [4, 8])
def test_vectorized_rng_matches_serial_state_updates(kind, lanes):
    dtype = "uint32" if kind == "uint32" else "float" + kind[-2:]

    def program(vectorized):
        @T.prim_func
        def kernel(Out: T.Tensor((128, lanes), dtype)):
            with T.Kernel(1, threads=128):
                tx = T.get_thread_binding()
                T.rng_init(42)
                if vectorized:
                    for j in T.vectorized(lanes):
                        Out[tx, j] = _draw(kind)
                else:
                    for j in T.serial(lanes):
                        Out[tx, j] = _draw(kind)

        return kernel

    scalar = tilelang.compile(program(False), target="musa", out_idx=[0])
    vector = tilelang.compile(program(True), target="musa", out_idx=[0])
    assert "random_values" in vector.get_kernel_source()
    assert torch.equal(vector().cpu(), scalar().cpu())


def _lower(func):
    target = tvm.target.Target(_TARGET)
    with target, tvm.transform.PassContext():
        return tilelang.lower(func, target=target, enable_device_compile=False).kernel_source


def _sdk_oracle(generator, kind):
    dtype = "unsigned int" if kind == "uint32" else "double" if kind.endswith("64") else "float"
    draw = "murand" if kind == "uint32" else "murand_" + kind[:-2] + ("_double" if kind.endswith("64") else "")
    return f"""
#include <murand_kernel.h>
__device__ __forceinline__ void rng_reference(
    {dtype} *out, unsigned long long seed, unsigned long long seq,
    unsigned long long off) {{
  {generator} state;
  murand_init(seed, seq, off, &state);
  for (int i = 0; i < 8; ++i) out[i] = {draw}(&state);
}}
"""


def _assert_bits(actual, expected):
    dtype = torch.int64 if actual.element_size() == 8 else torch.int32
    torch.testing.assert_close(actual.cpu().contiguous().view(dtype), expected.cpu().contiguous().view(dtype), atol=0, rtol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("generator", _GENERATORS)
@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("default_seq,offset", [(False, 0), (True, 13)])
def test_rng_matches_public_sdk(generator, kind, default_seq, offset):
    dtype = "uint32" if kind == "uint32" else "float64" if kind.endswith("64") else "float32"
    prelude = _sdk_oracle(generator, kind)

    @T.prim_func
    def kernel(Seed: T.Tensor((3,), T.uint64), A: T.Tensor((128, 8), dtype), B: T.Tensor((128, 8), dtype)):
        with T.Kernel(2, threads=64) as bx:
            T.import_source(prelude)
            tx = T.get_thread_binding()
            row = bx * 64 + tx
            if default_seq:
                T.rng_init(Seed[0], off=Seed[2], generator=generator)
            else:
                T.rng_init(Seed[0], seq=Seed[1] + T.cast(row, T.uint64), off=Seed[2], generator=generator)
            for i in T.serial(8):
                A[row, i] = _draw(kind)
            if default_seq:
                T.call_extern("handle", "rng_reference", T.address_of(B[row, 0]), Seed[0], T.cast(row, T.uint64), Seed[2])
            else:
                T.call_extern("handle", "rng_reference", T.address_of(B[row, 0]), Seed[0], Seed[1] + T.cast(row, T.uint64), Seed[2])

    compiled = tilelang.compile(kernel, out_idx=[1, 2], target=_TARGET, execution_backend="tvm_ffi")
    assert "tl_templates/musa/common/random.h" in compiled.get_kernel_source()
    seeds = torch.tensor([(1 << 63) + 73, (1 << 33) + 5, offset], dtype=torch.uint64).to("musa")
    actual, expected = compiled(seeds)
    torch.musa.synchronize()
    _assert_bits(actual, expected)
    again, _ = compiled(seeds)
    torch.musa.synchronize()
    _assert_bits(again, actual)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("generator", _GENERATORS)
def test_rng_develop_generator_alias(generator):
    legacy = generator.replace("murand", "curand")

    @T.prim_func
    def kernel(A: T.Tensor((64,), T.uint32), B: T.Tensor((64,), T.uint32)):
        with T.Kernel(1, threads=64):
            tx = T.get_thread_binding()
            T.rng_init((1 << 63) + 91, seq=tx, generator=generator)
            A[tx] = T.rng_rand()
            T.rng_init((1 << 63) + 91, seq=tx, generator=legacy)
            B[tx] = T.rng_rand()

    compiled = tilelang.compile(kernel, out_idx=[0, 1], target=_TARGET, execution_backend="tvm_ffi")
    a, b = compiled()
    torch.musa.synchronize()
    _assert_bits(a, b)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dynamic_grid", [False, True])
def test_rng_default_sequence_is_flattened_3d(dynamic_grid):
    # 2*3*2 blocks, 8*2*2 threads. Compare default and explicit flattening.
    grid_x = T.dynamic("gx") if dynamic_grid else 2

    @T.prim_func
    def kernel(A: T.Tensor((grid_x, 3, 2, 8, 2, 2), T.uint32), B: T.Tensor((grid_x, 3, 2, 8, 2, 2), T.uint32)):
        with T.Kernel(grid_x, 3, 2, threads=(8, 2, 2)) as (bx, by, bz):
            tx, ty, tz = T.get_thread_bindings()
            seq = tx + 8 * (ty + 2 * tz) + 32 * (bx + grid_x * (by + 3 * bz))
            T.rng_init(97)
            A[bx, by, bz, tx, ty, tz] = T.rng_rand()
            T.rng_init(97, seq=seq)
            B[bx, by, bz, tx, ty, tz] = T.rng_rand()

    compiled = tilelang.compile(kernel, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    a = torch.empty((2, 3, 2, 8, 2, 2), dtype=torch.uint32, device="musa")
    b = compiled(a)
    torch.musa.synchronize()
    _assert_bits(a, b)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("unrolled", [False, True])
def test_rng_inner_state_does_not_escape_branch_or_loop(unrolled):
    loop = T.unroll if unrolled else T.serial
    prelude = """
#include <murand_kernel.h>
__device__ __forceinline__ void rng_scoped_reference(unsigned int *out, int tx) {
  murandStatePhilox4_32_10_t outer;
  murand_init(101, tx, 0, &outer);
  out[0] = murand(&outer);
  if ((tx & 1) == 0) {
    murandStateXORWOW_t inner;
    murand_init(103, tx, 0, &inner);
    out[1] = murand(&inner);
  } else {
    out[1] = murand(&outer);
  }
  for (int i = 0; i < 2; ++i) {
    murandStateMRG32k3a_t inner;
    murand_init(107 + i, tx, 0, &inner);
    out[2 + i] = murand(&inner);
  }
  out[4] = murand(&outer);
}
"""

    @T.prim_func
    def kernel(A: T.Tensor((64, 5), T.uint32), B: T.Tensor((64, 5), T.uint32)):
        with T.Kernel(1, threads=64):
            T.import_source(prelude)
            tx = T.get_thread_binding()
            T.rng_init(101, seq=tx)
            A[tx, 0] = T.rng_rand()
            if tx % 2 == 0:
                T.rng_init(103, seq=tx, generator="murandStateXORWOW_t")
                A[tx, 1] = T.rng_rand()
            else:
                A[tx, 1] = T.rng_rand()
            for i in loop(2):
                T.rng_init(107 + i, seq=tx, generator="murandStateMRG32k3a_t")
                A[tx, 2 + i] = T.rng_rand()
            A[tx, 4] = T.rng_rand()
            T.call_extern("handle", "rng_scoped_reference", T.address_of(B[tx, 0]), tx)

    compiled = tilelang.compile(kernel, out_idx=[0, 1], target=_TARGET, execution_backend="tvm_ffi")
    a, b = compiled()
    torch.musa.synchronize()
    _assert_bits(a, b)


@tilelang.testing.requires_musa
def test_rng_default_sequence_without_explicit_threads():
    @T.prim_func
    def kernel(A: T.Tensor((256,), T.uint32), B: T.Tensor((256,), T.uint32)):
        with T.Kernel(1):
            T.rng_init(137)
            for i in T.Parallel(256):
                A[i] = T.rng_rand()
            T.rng_init(137)
            for j in T.Parallel(256):
                B[j] = T.rng_rand()

    compiled = tilelang.compile(kernel, out_idx=[0, 1], target=_TARGET, execution_backend="tvm_ffi")
    assert "tl::rng_sequence()" in compiled.get_kernel_source()
    a, b = compiled()
    torch.musa.synchronize()
    _assert_bits(a, b)
    assert torch.unique(a.cpu().to(torch.int64)).numel() > 64


@tilelang.testing.requires_musa
@pytest.mark.parametrize("where", ["missing", "branch", "loop", "unrolled", "previous_kernel"])
def test_rng_rejects_uninitialized_or_expired_state(where):
    loop = T.unroll if where == "unrolled" else T.serial

    @T.prim_func
    def kernel(A: T.Tensor((64,), T.uint32)):
        if where == "previous_kernel":
            with T.Kernel(1, threads=64):
                T.rng_init(109)
                A[T.get_thread_binding()] = T.rng_rand()
        with T.Kernel(1, threads=64):
            tx = T.get_thread_binding()
            if where == "branch" and tx % 2 == 0:
                T.rng_init(113)
                A[tx] = T.rng_rand()
            if where in ("loop", "unrolled"):
                for i in loop(2):
                    T.rng_init(127 + i)
                    A[tx] = T.rng_rand()
            A[tx] = T.rng_rand()

    with pytest.raises(Exception, match="Call rng_init"):
        _lower(kernel)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("kind", ["generator", "bit", "dist", "seed_type", "seq_type", "off_type", "seed_overflow"])
def test_rng_frontend_rejects_invalid_parameters(kind):
    with pytest.raises((TypeError, ValueError)):

        @T.prim_func
        def kernel(A: T.Tensor((64,), T.float32)):
            with T.Kernel(1, threads=64):
                if kind == "generator":
                    T.rng_init(131, generator="unknown")
                elif kind == "seed_type":
                    T.rng_init(1.25)
                elif kind == "seq_type":
                    T.rng_init(131, seq=1.25)
                elif kind == "off_type":
                    T.rng_init(131, off=1.25)
                elif kind == "seed_overflow":
                    T.rng_init(1 << 64)
                else:
                    T.rng_init(131)
                A[T.get_thread_binding()] = T.rng_rand_float(bit=16 if kind == "bit" else 32, dist="bad" if kind == "dist" else "uniform")
