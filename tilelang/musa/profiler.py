"""MUSA event and torch-profiler timing, isolated from other device backends."""

from math import isfinite

import torch

from tilelang.profiler.wall import bench_with_wall

_CACHE_FLUSH_ID = "tilelang::cache_flush"


def _events(fn, cache, count, quantiles, return_mode):
    starts = [torch.musa.Event(enable_timing=True) for _ in range(count)]
    ends = [torch.musa.Event(enable_timing=True) for _ in range(count)]
    for start, end in zip(starts, ends):
        cache.zero_()
        start.record()
        fn()
        end.record()
    torch.musa.synchronize()
    times = torch.tensor([start.elapsed_time(end) for start, end in zip(starts, ends)])
    if quantiles is not None:
        values = torch.quantile(times, torch.tensor(quantiles, dtype=times.dtype)).tolist()
        return values[0] if len(values) == 1 else values
    return getattr(torch, return_mode)(times).item()


def _profile(fn, cache, count):
    # Keep the develop "cupti" selector as an API spelling. On MUSA this
    # records MUSA activities, not CUDA/CUPTI activities.
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.MUSA],
        schedule=torch.profiler.schedule(wait=1, warmup=0, active=1, repeat=1),
    ) as profiler:
        for _ in range(2):
            for _ in range(count):
                with torch.profiler.record_function(_CACHE_FLUSH_ID):
                    cache.zero_()
                fn()
            profiler.step()
    total, excluded = 0.0, 0.0
    for event in profiler.events():
        if getattr(getattr(event, "device_type", None), "name", "").upper() not in {"MUSA", "PRIVATEUSE1"}:
            continue
        if not event.is_user_annotation:
            total += event.self_device_time_total
        elif event.key == _CACHE_FLUSH_ID:
            excluded += event.self_device_time_total
    return (total - excluded) / count * 1e-3


def do_bench(
    fn,
    warmup=25,
    rep=100,
    _n_warmup=0,
    _n_repeat=0,
    quantiles=None,
    fast_flush=True,
    backend="event",
    return_mode="mean",
    device=None,
    cache_size=256,
    early_stop_baseline=None,
):
    """Time a callable on the selected MUSA device; results are milliseconds."""
    if backend not in {"event", "cupti", "wall"}:
        raise ValueError(f"backend={backend!r} is not supported on MUSA; use 'event', 'cupti' or 'wall'")
    if return_mode not in {"min", "max", "mean", "median"}:
        raise ValueError(f"Invalid return_mode: {return_mode}")
    if any(not isfinite(value) or value < 0 for value in (warmup, rep)):
        raise ValueError("warmup and rep must be finite, non-negative millisecond budgets")
    if _n_warmup < 0 or _n_repeat < 0:
        raise ValueError("Iteration overrides must be non-negative")
    if quantiles is not None and any(not 0 <= value <= 1 for value in quantiles):
        raise ValueError("quantiles must be between 0 and 1")
    if cache_size < 0:
        raise ValueError("cache_size must be non-negative")
    selected = (
        torch.device("musa", device)
        if isinstance(device, int)
        else torch.device(device)
        if device is not None
        else torch.device("musa", torch.musa.current_device())
    )
    if selected.type != "musa":
        raise ValueError(f"MUSA timing requires a MUSA device, got {selected}")
    with torch.musa.device(selected):
        fn()
        torch.musa.synchronize()
        cache = None
        if backend == "wall":
            estimate = bench_with_wall(fn, 5, synchronize=torch.musa.synchronize)
        else:
            cache = torch.empty(
                cache_size * 1024 * 1024 // (4 if fast_flush else 1), dtype=torch.int32 if fast_flush else torch.int8, device=selected
            )
            cache.zero_()
            torch.musa.synchronize()
            start, end = (torch.musa.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(5):
                cache.zero_()
                fn()
            end.record()
            end.synchronize()
            estimate = start.elapsed_time(end) / 5
        if early_stop_baseline is not None and estimate > early_stop_baseline:
            return [estimate] * len(quantiles) if quantiles is not None and len(quantiles) != 1 else estimate
        estimate = max(estimate, 1e-6)
        for _ in range(_n_warmup or max(1, int(warmup / estimate))):
            fn()
        count = _n_repeat or max(1, int(rep / estimate))
        if backend == "wall":
            return bench_with_wall(fn, count, quantiles, return_mode, torch.musa.synchronize)
        if backend == "cupti":
            return _profile(fn, cache, count)
        return _events(fn, cache, count, quantiles, return_mode)
