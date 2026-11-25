"""Frozen MHC launch configuration policy."""


def _resolve_big_fuse_config(
    num_tokens: int,
    threads: int | None,
    hidden_block: int | None,
    pass_config: str,
) -> tuple[int, int, str]:
    is_decode_like = num_tokens <= 64
    if threads is None or threads <= 0:
        threads = 128
    if hidden_block is None or hidden_block <= 0:
        hidden_block = 256 if is_decode_like else 1024
    pass_config = pass_config.strip().lower()
    if pass_config == "auto":
        pass_config = "burst" if is_decode_like else "safe"
    if pass_config not in ("safe", "burst", "aggressive", "none"):
        raise ValueError(f"pass_config must be one of 'auto', 'safe', 'burst', 'aggressive', or 'none', got {pass_config!r}")
    return threads, hidden_block, pass_config
