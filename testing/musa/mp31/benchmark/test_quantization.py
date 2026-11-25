"""MP31 quantization model kernels migrated from develop CI."""

from typing import Optional, Tuple
from typing import Any
from math import gcd

import torch
import pytest
import tilelang
import tilelang.testing
import tilelang.language as T


pass_configs = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
}

BF16 = "bfloat16"
FP8 = "float8_e4m3fn"
FP32 = "float32"


def get_test_device() -> str:
    return "musa"


def ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


def align(x: int, y: int) -> int:
    return ceil_div(x, y) * y


def get_sf_shape(
    num_tokens: int,
    hidden: int,
    num_per_channels: int,
    use_ue8m0: bool,
    use_col_major_sf: bool,
) -> tuple[int, int]:
    num_scales = ceil_div(hidden, num_per_channels)
    num_scales = ceil_div(num_scales, 4) if use_ue8m0 else num_scales

    # For col-major SF, TMA must be aligned into 16 bytes
    # For UE8M0, we must use col-major SF, and 4 UE8M0 are expanded into the inner dim (token)
    num_sf_tokens = num_tokens
    if use_col_major_sf:
        num_sf_tokens = align(num_tokens, 4)
        num_sf_tokens = num_sf_tokens * 4 if use_ue8m0 else num_sf_tokens

    return (num_scales, num_sf_tokens) if use_col_major_sf else (num_sf_tokens, num_scales)


def get_sf_and_inv(amax: float, round_sf: bool, use_ue8m0: bool) -> tuple[Any, Any]:
    sf = amax / 448.0
    if not round_sf:
        return sf, 448.0 / amax

    # Round into 2's power
    bits = T.reinterpret("uint32", sf)
    exp = (bits >> 23) & 0xFF
    man_bits = bits & ((1 << 23) - 1)
    exp_scale = T.reinterpret("int32", exp - 127 + (man_bits != 0))
    if use_ue8m0:  # noqa: SIM108
        sf = T.Cast("uint8", exp_scale + 127)
    else:
        sf = T.reinterpret("float", (127 + exp_scale) << 23)
    return sf, T.reinterpret("float", (127 - exp_scale) << 23)


def get_num_sms_from_torch_device(device: torch.device, fallback: int = 8) -> int:
    if device.type == "cuda":
        return int(torch.cuda.get_device_properties(device).multi_processor_count)
    if device.type == "musa" and hasattr(torch, "musa"):
        return int(torch.musa.get_device_properties(device).multi_processor_count)
    return fallback


def _swiglu_apply_weight_to_fp8_tl(
    half_hidden: int,
    num_per_channels: int,
    use_col_major_scales: bool,
    round_scale: bool,
    ue8m0_scale: bool,
    num_ctas: int,
    has_topk_weights: bool,
    has_avail_tokens: bool,
    has_clamp_value: bool,
    output_bf16: bool,
    fast_math: bool,
) -> None:
    in_dtype = T.bfloat16
    w_dtype = T.float32
    out_dtype = T.float8_e4m3fn
    out_sf_dtype = T.uint8 if ue8m0_scale else T.float32
    num_dtype = T.int32
    num_tokens = T.dynamic("num_tokens")
    assert half_hidden % 16 == 0
    if not output_bf16:
        assert half_hidden % num_per_channels == 0

    num_block_h = max(half_hidden // gcd(half_hidden, 16 * 1024), 1)
    assert num_block_h <= num_ctas, "not supported hidden size"
    blk_h = half_hidden // num_block_h

    layout_h = blk_h // 16

    blk_n = 1024 // layout_h

    def local_layout(i, j):  # noqa: ANN001
        thread_id = i * layout_h + j // 16
        local_id = j % 16
        return thread_id, local_id

    def local_layout_3d(i, j, k):  # noqa: ANN001
        return local_layout(i, j * num_per_channels + k)

    @T.macro
    def main(
        bi: int,
        bh: int,
        num_ctas: int,
        x: T.Tensor[(num_tokens, half_hidden * 2), in_dtype],  # type: ignore
        topk_weights: T.Tensor[num_tokens, w_dtype],  # type: ignore
        avail_tokens: T.Tensor[1, num_dtype],  # type: ignore
        out: T.Tensor[(num_tokens, half_hidden), out_dtype],  # type: ignore
        out_sf: T.Tensor[get_sf_shape(num_tokens, half_hidden, num_per_channels, ue8m0_scale, use_col_major_scales), out_sf_dtype],  # type: ignore
        out_bf16: T.Tensor[(num_tokens, half_hidden), T.bfloat16],  # type: ignore
        clamp_value: T.float32,
    ):
        gate_frag = T.alloc_fragment((blk_n, blk_h), T.float32)
        up_frag = T.alloc_fragment((blk_n, blk_h), T.float32)
        y_frag = T.alloc_fragment((blk_n, blk_h // num_per_channels, num_per_channels), T.float32)
        y_f8_frag = T.alloc_fragment((blk_n, blk_h), out_dtype)
        T.annotate_layout(
            {
                gate_frag: T.Fragment(gate_frag.shape, forward_fn=local_layout),
                up_frag: T.Fragment(up_frag.shape, forward_fn=local_layout),
                y_frag: T.Fragment(y_frag.shape, forward_fn=local_layout_3d),
                y_f8_frag: T.Fragment(y_f8_frag.shape, forward_fn=local_layout),
            }
        )

        T.assume(0 <= bh * blk_h + blk_h <= half_hidden)

        for i, j in T.Parallel(blk_n, blk_h):
            gate_frag[i, j] = x[bi + i * num_ctas, bh * blk_h + j]
        for i, j in T.Parallel(blk_n, blk_h):
            up_frag[i, j] = x[bi + i * num_ctas, half_hidden + bh * blk_h + j]

        topk_weight = T.alloc_fragment((blk_n,), T.float32)
        for i in T.Parallel(blk_n):
            topk_weight[i] = topk_weights[bi + i * num_ctas] if has_topk_weights else 1.0

        zero = T.alloc_var(T.float32, 0.0)
        for i, j in T.Parallel(blk_n, blk_h):
            if has_clamp_value:
                up_frag[i, j] = T.min(clamp_value, T.max(-clamp_value, up_frag[i, j]))
                gate_frag[i, j] = T.min(clamp_value, gate_frag[i, j])
            y_frag[i, j // num_per_channels, j % num_per_channels] = (
                gate_frag[i, j] / (1 + T.exp(-gate_frag[i, j])) * up_frag[i, j] * topk_weight[i] + zero
            )  # HACK : + 0 for vectorize

        y_max_frag = T.alloc_fragment((blk_n, blk_h // num_per_channels), T.float32)
        sf_inv_frag = T.alloc_fragment((blk_n, blk_h // num_per_channels), T.float32)
        T.reduce_absmax(T.reshape(y_frag, (blk_n, blk_h // num_per_channels, num_per_channels)), y_max_frag)
        for i, j in T.Parallel(blk_n, blk_h // num_per_channels):
            clamped_amax = T.max(y_max_frag[i, j], 1e-4)
            sf, sf_inv = get_sf_and_inv(clamped_amax, round_scale, ue8m0_scale)
            i_index = bi + i * num_ctas
            j_index = blk_h // num_per_channels * bh + j
            # Store SF
            if ue8m0_scale:
                out_sf[j_index // 4, i_index * 4 + j_index % 4] = sf
            elif use_col_major_scales:
                out_sf[j_index, i_index] = sf
            else:
                out_sf[i_index, j_index] = sf
            sf_inv_frag[i, j] = sf_inv

        for i, j in T.Parallel(blk_n, blk_h):
            y_f8_frag[i, j] = y_frag[i, j // num_per_channels, j % num_per_channels] * sf_inv_frag[i, j // num_per_channels]

        for i, j in T.Parallel(blk_n, blk_h):
            out[bi + i * num_ctas, blk_h * bh + j] = y_f8_frag[i, j]

        if output_bf16:
            for i, j in T.Parallel(blk_n, blk_h):
                out_bf16[bi + i * num_ctas, blk_h * bh + j] = y_frag[i, j // num_per_channels, j % num_per_channels]

    @T.prim_func
    def _swiglu_apply_weight_to_fp8(
        x: T.Tensor[(num_tokens, half_hidden * 2), in_dtype],  # type: ignore
        topk_weights: T.Tensor[num_tokens, w_dtype],  # type: ignore
        avail_tokens: T.Tensor[1, num_dtype],  # type: ignore
        out: T.Tensor[(num_tokens, half_hidden), out_dtype],  # type: ignore
        out_sf: T.Tensor[get_sf_shape(num_tokens, half_hidden, num_per_channels, ue8m0_scale, use_col_major_scales), out_sf_dtype],  # type: ignore
        out_bf16: T.Tensor[(num_tokens, half_hidden), T.bfloat16],  # type: ignore
        clamp_value: T.float32,
    ):
        # we actually don't use this
        _ = num_tokens
        # simplest schedule: one token one block, but pipelined as persistent
        with T.Kernel(num_ctas, threads=1024) as cta_id:
            avail_tokens_l = avail_tokens[0] if has_avail_tokens else num_tokens
            T.assume(0 <= avail_tokens_l <= num_tokens)
            thread_idx = T.get_thread_binding()
            new_num_ctas = num_ctas // num_block_h
            if cta_id >= new_num_ctas * num_block_h:
                T.thread_return()
            for bi in T.serial(cta_id // num_block_h, avail_tokens_l - thread_idx // layout_h * new_num_ctas, new_num_ctas * blk_n):
                main(bi, cta_id % num_block_h, new_num_ctas, x, topk_weights, avail_tokens, out, out_sf, out_bf16, clamp_value)

    return _swiglu_apply_weight_to_fp8


def swiglu_apply_weight_to_fp8(
    x: torch.Tensor,
    topk_weights: torch.Tensor | None,
    avail_tokens: torch.Tensor | None,
    num_per_channels: int,
    use_col_major_scales: bool,
    round_scale: bool,
    ue8m0_scale: bool,
    clamp_value: float | None = None,
    fmt: str = "e4m3",
    num_sms: int | None = None,
    output_bf16: bool = False,
    fast_math: bool = True,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    assert fmt == "e4m3"
    if num_sms is None:
        num_sms = get_num_sms_from_torch_device(x.device)

    num_tokens, hidden_size = x.shape
    assert hidden_size % (2 * num_per_channels) == 0

    y = torch.empty(
        (num_tokens, hidden_size // 2),
        device=x.device,
        dtype=torch.float8_e4m3fn,
    )
    y_sf = torch.empty(
        get_sf_shape(num_tokens, hidden_size // 2, num_per_channels, ue8m0_scale, use_col_major_scales),
        device=x.device,
        dtype=(torch.uint8 if ue8m0_scale else torch.float32),
    )

    y_bf16 = torch.empty((num_tokens, hidden_size // 2), device=x.device, dtype=torch.bfloat16) if output_bf16 else None

    if num_tokens > 0:
        pass_configs = {
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: fast_math,
        }
        program = _swiglu_apply_weight_to_fp8_tl(
            hidden_size // 2,
            num_per_channels,
            use_col_major_scales,
            round_scale,
            ue8m0_scale,
            num_sms,
            topk_weights is not None,
            avail_tokens is not None,
            clamp_value is not None,
            output_bf16,
            fast_math,
        )
        kernel = tilelang.compile(
            program, target={"kind": "musa", "arch": "mp_31"}, execution_backend="tvm_ffi", out_idx=[], pass_configs=pass_configs
        )
        kernel(x, topk_weights, avail_tokens.view(1) if avail_tokens is not None else None, y, y_sf, y_bf16, clamp_value or 0.0)

    if ue8m0_scale:
        if num_tokens == 0:
            y_sf.as_strided_(y_sf.size(), (0, 1))
        y_sf = y_sf.view(dtype=torch.int32)
    if output_bf16:
        return y, y_sf.T[:num_tokens], y_bf16
    else:
        return y, y_sf.T[:num_tokens]


def _normalize_scale_layout(y_sf: torch.Tensor, num_tokens: int, num_scales: int) -> torch.Tensor:
    if tuple(y_sf.shape) == (num_tokens, num_scales):
        return y_sf.contiguous()
    if tuple(y_sf.shape) == (num_scales, num_tokens):
        return y_sf.T.contiguous()
    raise AssertionError(f"Unexpected scale tensor shape: {tuple(y_sf.shape)}")


def _run_swiglu_apply_weight_to_fp8_case(print_summary: bool = False) -> dict[str, float]:
    device = torch.device("musa")
    num_tokens = 64
    half_hidden = 256
    num_per_channels = 64
    hidden_size = half_hidden * 2
    clamp_value = 5.0

    num_sms = max(1, min(8, get_num_sms_from_torch_device(device)))

    x = torch.randn((num_tokens, hidden_size), device=device, dtype=torch.bfloat16)
    topk_weights = torch.rand((num_tokens,), device=device, dtype=torch.float32)
    avail_tokens = torch.tensor(num_tokens, device=device, dtype=torch.int32)

    y_fp8, y_sf, y_bf16 = swiglu_apply_weight_to_fp8(
        x=x,
        topk_weights=topk_weights,
        avail_tokens=avail_tokens,
        num_per_channels=num_per_channels,
        use_col_major_scales=False,
        round_scale=False,
        ue8m0_scale=False,
        clamp_value=clamp_value,
        num_sms=num_sms,
        output_bf16=True,
        fast_math=False,
    )

    num_scales = half_hidden // num_per_channels
    sf_token_group = _normalize_scale_layout(y_sf, num_tokens=num_tokens, num_scales=num_scales)

    assert y_bf16 is not None
    assert y_fp8.shape == (num_tokens, half_hidden)
    assert sf_token_group.shape == (num_tokens, num_scales)
    assert y_fp8.dtype == torch.float8_e4m3fn
    assert sf_token_group.dtype == torch.float32
    assert y_bf16.dtype == torch.bfloat16

    gate = x[:, :half_hidden].float()
    up = x[:, half_hidden:].float()
    up = up.clamp(-clamp_value, clamp_value)
    gate = torch.minimum(gate, torch.tensor(clamp_value, device=device, dtype=gate.dtype))
    y_ref = (gate / (1.0 + torch.exp(-gate))) * up * topk_weights.view(num_tokens, 1)

    bf16_err = (y_bf16.float() - y_ref).abs()
    y_deq = y_fp8.float().reshape(num_tokens, num_scales, num_per_channels) * sf_token_group.float().reshape(num_tokens, num_scales, 1)
    y_deq = y_deq.reshape(num_tokens, half_hidden)
    fp8_err = (y_deq - y_ref).abs()
    fp8_rel_l2 = (torch.linalg.norm((y_deq - y_ref).reshape(-1)) / (torch.linalg.norm(y_ref.reshape(-1)) + 1e-6)).item()

    stats = {
        "num_sms": float(num_sms),
        "bf16_max_abs_err": bf16_err.max().item(),
        "bf16_mean_abs_err": bf16_err.mean().item(),
        "fp8_max_abs_err": fp8_err.max().item(),
        "fp8_mean_abs_err": fp8_err.mean().item(),
        "fp8_rel_l2": fp8_rel_l2,
    }

    assert torch.isfinite(y_deq).all().item()
    assert stats["bf16_max_abs_err"] < 0.03
    assert stats["fp8_rel_l2"] < 0.06

    if print_summary:
        print(f"num_sms={int(stats['num_sms'])}")
        print("bf16_max_abs_err={:.6f}, bf16_mean_abs_err={:.6f}".format(stats["bf16_max_abs_err"], stats["bf16_mean_abs_err"]))
        print(
            "fp8_max_abs_err={:.6f}, fp8_mean_abs_err={:.6f}, fp8_rel_l2={:.6f}".format(
                stats["fp8_max_abs_err"], stats["fp8_mean_abs_err"], stats["fp8_rel_l2"]
            )
        )
    return stats


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_swiglu_apply_weight_to_fp8() -> None:
    _run_swiglu_apply_weight_to_fp8_case(print_summary=False)


def _unpack_ue8m0_scales(scales, rows, groups):
    assert scales.dtype == torch.int32
    exponents = scales.cpu().contiguous().view(torch.uint8).reshape(rows, -1)[:, :groups]
    return torch.exp2(exponents.float() - 127)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("kind", ["per-token", "per-block", "swiglu"])
def test_representative_quantization(kind):
    from testing.musa.mp31.benchmark._tilekernels.quant.per_block_cast_kernel import per_block_cast
    from testing.musa.mp31.benchmark._tilekernels.quant.per_token_cast_kernel import per_token_cast
    from testing.musa.mp31.benchmark._tilekernels.quant.swiglu_forward_and_per_token_cast_kernel import swiglu_forward_and_per_token_cast

    rows, hidden = (4001, 4096) if kind == "swiglu" else (8001, 7168 if kind == "per-block" else 4096)
    x = torch.randn((rows, hidden * 2 if kind == "swiglu" else hidden), dtype=torch.bfloat16, device="musa")
    options = {"use_tma_aligned_col_major_sf": True, "round_sf": True, "use_packed_ue8m0": True}
    if kind == "per-block":
        y, packed = per_block_cast(x, "e4m3", block_size=(128, 128), **options)
    elif kind == "per-token":
        y, packed = per_token_cast(x, "e4m3", num_per_channels=128, **options)
    else:
        y, packed = swiglu_forward_and_per_token_cast(x, "e4m3", num_per_channels=128, **options)
    assert y.shape == (rows, hidden) and y.dtype == torch.float8_e4m3fn
    groups = hidden // 128
    sf_rows = ceil_div(rows, 128) if kind == "per-block" else rows
    scales = _unpack_ue8m0_scales(packed, sf_rows, groups)
    assert torch.isfinite(scales).all() and (scales > 0).all()
    values = x.cpu().float()
    if kind == "swiglu":
        gate, up = values.chunk(2, dim=1)
        reference = gate / (1 + torch.exp(-gate)) * up
        dequantized = y.cpu().float().reshape(rows, groups, 128) * scales[:, :, None]
        relative_l2 = torch.linalg.vector_norm(dequantized.reshape(rows, hidden) - reference) / torch.linalg.vector_norm(reference)
        assert float(relative_l2) < 0.06
    else:
        if kind == "per-block":
            padded = torch.zeros((sf_rows * 128, hidden), dtype=torch.float32)
            padded[:rows] = values
            amax = padded.reshape(sf_rows, 128, groups, 128).abs().amax(dim=(1, 3))
            expanded_scales = scales.repeat_interleave(128, dim=0)[:rows]
        else:
            amax = values.reshape(rows, groups, 128).abs().amax(dim=2)
            expanded_scales = scales
        expected_scales = torch.exp2(torch.ceil(torch.log2(amax.clamp_min(1e-4) / 448)))
        torch.testing.assert_close(scales, expected_scales, atol=0, rtol=0)
        reference = (values.reshape(rows, groups, 128) / expanded_scales[:, :, None]).to(torch.float8_e4m3fn)
        torch.testing.assert_close(y.cpu().float(), reference.reshape(rows, hidden).float(), atol=0, rtol=0)


def fast_log2_ceil(x):
    bits_x = T.reinterpret("uint32", x)
    exp_x = (bits_x >> 23) & 0xFF
    man_bits = bits_x & ((1 << 23) - 1)
    return T.Cast("int32", exp_x - 127 + T.if_then_else(man_bits != 0, 1, 0))


def fast_pow2(x):
    bits_x = (x + 127) << 23
    return T.reinterpret("float32", bits_x)


def fast_round_scale(amax, fp8_max_inv):
    return fast_pow2(fast_log2_ceil(amax * fp8_max_inv))


@tilelang.jit(target={"kind": "musa", "arch": "mp_31"}, execution_backend="tvm_ffi", pass_configs=pass_configs)
def act_quant_kernel(N, in_dtype=BF16, out_dtype=FP8, scale_dtype=FP32, round_scale=False):
    M = T.dynamic("M")
    fp8_min = -448.0
    fp8_max = 448.0
    fp8_max_inv = 1 / fp8_max
    num_stages = 0 if round_scale else 2
    blk_m = 32
    group_size = 128

    @T.prim_func
    def act_quant_kernel_(
        X: T.Tensor[(M, N), in_dtype],
        Y: T.Tensor[(M, N), out_dtype],
        S: T.Tensor[(M, T.ceildiv(N, group_size)), scale_dtype],
    ):
        with T.Kernel(T.ceildiv(M, blk_m), T.ceildiv(N, group_size), threads=128) as (
            pid_m,
            pid_n,
        ):
            x_shared = T.alloc_shared((blk_m, group_size), in_dtype)
            x_local = T.alloc_fragment((blk_m, group_size), in_dtype)
            amax_local = T.alloc_fragment((blk_m,), scale_dtype)
            s_local = T.alloc_fragment((blk_m,), scale_dtype)
            y_local = T.alloc_fragment((blk_m, group_size), out_dtype)
            y_shared = T.alloc_shared((blk_m, group_size), out_dtype)

            for _ in T.Pipelined(1, num_stages=num_stages):
                T.copy(X[pid_m * blk_m, pid_n * group_size], x_shared)
                T.copy(x_shared, x_local)
                T.reduce_absmax(x_local, amax_local, dim=1)
                for i in T.Parallel(blk_m):
                    amax_local[i] = T.max(amax_local[i], 1e-4)
                    if round_scale:
                        s_local[i] = fast_round_scale(amax_local[i], fp8_max_inv)
                    else:
                        s_local[i] = amax_local[i] * fp8_max_inv
                for i, j in T.Parallel(blk_m, group_size):
                    y_local[i, j] = T.clamp(x_local[i, j] / s_local[i], fp8_min, fp8_max)
                for i in T.Parallel(blk_m):
                    S[pid_m * blk_m + i, pid_n] = s_local[i]
                T.copy(y_local, y_shared)
                T.copy(y_shared, Y[pid_m * blk_m, pid_n * group_size])

    return act_quant_kernel_


def act_quant(x: torch.Tensor, block_size: int = 128, scale_fmt: Optional[str] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.is_contiguous(), "Input tensor must be contiguous"
    assert x.size(-1) % block_size == 0, f"Last dimension size must be divisible by block_size (block_size={block_size})"
    N = x.size(-1)
    y = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    s = x.new_empty(*x.size()[:-1], N // block_size, dtype=torch.float32)
    kernel = act_quant_kernel(N, round_scale=scale_fmt is not None)
    kernel(x.view(-1, N), y.view(-1, N), s.view(-1, N // block_size))
    return y, s


def act_quant_torch(
    x: torch.Tensor,
    block_size: int = 128,
    round_scale: bool = False,
    fp8_min: float = -448.0,
    fp8_max: float = 448.0,
):
    assert x.is_contiguous(), "Input must be contiguous"
    assert x.shape[-1] % block_size == 0, "Last dim must be divisible by block_size"

    orig_shape = x.shape
    N = x.shape[-1]
    M = x.numel() // N
    x2d = x.view(M, N)

    n_groups = N // block_size
    x_blocks = x2d.view(M, n_groups, block_size).to(torch.float32)
    amax = x_blocks.abs().amax(dim=-1).clamp(min=1e-4)

    inv_max = 1.0 / fp8_max
    if round_scale:
        scale = torch.pow(2.0, torch.ceil(torch.log2(amax * inv_max)))
    else:
        scale = amax * inv_max
    scale = scale.to(torch.float32)

    y_blocks = torch.clamp(x_blocks / scale.unsqueeze(-1), fp8_min, fp8_max)
    y = y_blocks.to(torch.float8_e4m3fn).view(*orig_shape)
    s = scale.view(*orig_shape[:-1], n_groups)
    return y, s


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_act_quant(
    batch_size: int = 512,
    hidden_dim: int = 8192,
    dtype=torch.bfloat16,
    block_size: int = 128,
    scale_fmt: Optional[str] = None,
    check_correctness: bool = True,
):
    torch.random.manual_seed(0)
    device = get_test_device()
    x = torch.randn(batch_size, hidden_dim, dtype=dtype).contiguous().to(device)

    y, s = act_quant(x, block_size=block_size, scale_fmt=scale_fmt)

    if check_correctness:
        y_ref, s_ref = act_quant_torch(x, block_size=block_size, round_scale=(scale_fmt is not None))
        torch.testing.assert_close(y.float().cpu(), y_ref.float().cpu(), rtol=0.0, atol=0.0)
        torch.testing.assert_close(s.cpu(), s_ref.cpu(), rtol=1e-2, atol=1e-2)
        print("assert_tensors_similar passed")

    def fn():
        return act_quant(x, block_size=block_size, scale_fmt=scale_fmt)

    from tilelang.profiler import do_bench

    ms = do_bench(fn, rep=100, warmup=250)
    io_bytes = x.numel() * 2 + y.numel() * 1 + s.numel() * 4
    # Approximate op count for quantize path (abs/max/scale/div/clamp style ops).
    total_flops = 4 * x.numel()
    bandwidth_tbps = io_bytes / (ms * 1e-3) / 1e12
    tflops = total_flops / ms * 1e-9
    print(
        f"[PERF] case=act_quant device={device} "
        f"params=batch_size={batch_size},hidden_dim={hidden_dim},dtype={dtype},"
        f"block_size={block_size},scale_fmt={scale_fmt}"
    )
    print(f"[PERF] avg_time_ms={ms:.3f} bandwidth_TBps={bandwidth_tbps:.6f} tflops={tflops:.6f}")


@tilelang.jit(target={"kind": "musa", "arch": "mp_31"}, execution_backend="tvm_ffi", out_idx=[4], pass_configs=pass_configs)
def fp8_index_kernel(h: int, d: int):
    b = T.dynamic("b")
    m = T.dynamic("m")
    n = T.dynamic("n")

    blk_n1 = 128
    blk_n2 = 128

    @T.prim_func
    def fp8_index_kernel_(
        q: T.Tensor[(b, m, h, d), FP8],
        q_s: T.Tensor[(b, m, h), FP32],
        k: T.Tensor[(b, n, d), FP8],
        k_s: T.Tensor[(b, n), FP32],
        o: T.Tensor[(b, m, n), FP32],
    ) -> None:
        with T.Kernel(b, m, T.ceildiv(n, blk_n1)) as (i_b, i_m, i1_n):
            q_smem = T.alloc_shared((h, d), FP8)
            T.copy(q[i_b, i_m, 0, 0], q_smem)

            q_s_frag = T.alloc_fragment(h, FP32)
            T.copy(q_s[i_b, i_m, 0], q_s_frag)

            for i2_n in T.Pipelined(blk_n1 // blk_n2, num_stages=2):
                k_smem = T.alloc_shared((blk_n2, d), FP8)
                T.copy(k[i_b, i1_n * blk_n1 + i2_n * blk_n2, 0], k_smem)

                k_s_frag = T.alloc_fragment(blk_n2, FP32)
                T.copy(k_s[i_b, i1_n * blk_n1 + i2_n * blk_n2], k_s_frag)

                logits = T.alloc_fragment((blk_n2, h), FP32)
                T.gemm(
                    k_smem,
                    q_smem,
                    logits,
                    transpose_A=False,
                    transpose_B=True,
                    clear_accum=True,
                )

                for i_h, i3_n in T.Parallel(h, blk_n2):
                    logits[i3_n, i_h] = T.max(logits[i3_n, i_h], 0) * q_s_frag[i_h]

                logits_sum = T.alloc_fragment(blk_n2, FP32)
                T.reduce_sum(logits, logits_sum, dim=1)

                for i3_n in T.Parallel(blk_n2):
                    logits_sum[i3_n] *= k_s_frag[i3_n]

                T.copy(logits_sum, o[i_b, i_m, i1_n * blk_n1 + i2_n * blk_n2])

    return fp8_index_kernel_


def fp8_index(
    q: torch.Tensor,
    q_s: torch.Tensor,
    k: torch.Tensor,
    k_s: torch.Tensor,
) -> torch.Tensor:
    return fp8_index_kernel(q.shape[2], q.shape[3])(q, q_s, k, k_s)


def fp8_index_torch(
    q: torch.Tensor,
    q_s: torch.Tensor,
    k: torch.Tensor,
    k_s: torch.Tensor,
) -> torch.Tensor:
    q_f = q.float()
    k_f = k.float()
    logits = torch.einsum("bnd,bmhd->bmnh", k_f, q_f)
    logits = torch.relu(logits) * q_s.unsqueeze(2)
    out = logits.sum(dim=-1) * k_s.unsqueeze(1)
    return out


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_fp8_index(
    B: int = 64,
    M: int = 256,
    H: int = 32,
    D: int = 32,
    N: int = 1024,
    check_correctness: bool = True,
):
    torch.random.manual_seed(0)
    device = get_test_device()

    q_fp32 = torch.randn(B, M, H, D, dtype=torch.float32).to(device)
    k_fp32 = torch.randn(B, N, D, dtype=torch.float32).to(device)
    q = q_fp32.to(torch.float8_e4m3fn).contiguous()
    k = k_fp32.to(torch.float8_e4m3fn).contiguous()
    q_s = torch.rand(B, M, H, dtype=torch.float32).contiguous().to(device)
    k_s = torch.rand(B, N, dtype=torch.float32).contiguous().to(device)

    o = fp8_index(q, q_s, k, k_s)

    if check_correctness:
        o_ref = fp8_index_torch(q, q_s, k, k_s)
        torch.testing.assert_close(o.to(torch.float32).cpu(), o_ref.to(torch.float32).cpu(), rtol=1.25e-2, atol=1.25e-2)
        print("assert_tensors_similar passed")

    def fn():
        return fp8_index(q, q_s, k, k_s)

    from tilelang.profiler import do_bench

    ms = do_bench(fn, rep=100, warmup=250)
    io_bytes = q.numel() * 1 + k.numel() * 1 + q_s.numel() * 4 + k_s.numel() * 4 + o.numel() * 4
    total_flops = B * M * N * H * D * 2
    bandwidth_tbps = io_bytes / (ms * 1e-3) / 1e12
    tflops = total_flops / ms * 1e-9
    print(f"[PERF] case=fp8_index device={device} params=B={B},M={M},N={N},H={H},D={D}")
    print(f"[PERF] avg_time_ms={ms:.3f} bandwidth_TBps={bandwidth_tbps:.6f} tflops={tflops:.6f}")
