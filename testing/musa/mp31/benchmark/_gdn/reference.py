"""Independent CPU references for the frozen GDN integration workloads."""

import torch
import torch.nn.functional as F


def check_decode(q, k, v, a_log, a, dt_bias, b, initial_state, output, state, *, update_state):
    """Decode/MTP use VK state; normalization and gate evaluation are FP32."""
    q, k, v = (x.detach().float().cpu() for x in (q, k, v))
    a_log, a, dt_bias, b = (x.detach().float().cpu() for x in (a_log, a, dt_bias, b))
    q *= torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
    k *= torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    heads = v.shape[2]
    q = q.repeat_interleave(heads // q.shape[2], dim=2) * (q.shape[-1] ** -0.5)
    k = k.repeat_interleave(heads // k.shape[2], dim=2)
    alpha = torch.exp(-torch.exp(a_log) * F.softplus(a + dt_bias))
    beta = torch.sigmoid(b)
    # Bound reference scratch memory even for B512/H64/128x128 state.
    for begin in range(0, q.shape[0], 16):
        end = min(begin + 16, q.shape[0])
        expected_state = initial_state[begin:end].clone()
        expected_output = []
        for token in range(q.shape[1]):
            keys = k[begin:end, token]
            expected_state *= alpha[begin:end, token, :, None, None]
            old_value = torch.matmul(expected_state, keys.unsqueeze(-1)).squeeze(-1)
            residual = beta[begin:end, token, :, None] * (v[begin:end, token] - old_value)
            expected_state += residual.unsqueeze(-1) * keys.unsqueeze(-2)
            expected_output.append(torch.matmul(expected_state, q[begin:end, token].unsqueeze(-1)).squeeze(-1))
        expected_output = torch.stack(expected_output, dim=1).to(output.dtype)
        torch.testing.assert_close(output[begin:end].cpu(), expected_output, rtol=0.02, atol=0.02)
        if update_state:
            torch.testing.assert_close(state[begin:end].cpu(), expected_state, rtol=0.02, atol=0.02)
        else:
            torch.testing.assert_close(state[begin:end].cpu(), initial_state[begin:end], rtol=0, atol=0)


def prefill_chunk(q, k, v, alpha, beta, state, scale):
    """Evaluate one chunk with a dense CPU triangular solve, not TileLang KKT.

    All inputs are FP32 and head-major. This internal recurrence uses KV;
    the caller converts the kernel's VK state at the boundary.
    The solve accounts for every preceding delta update within this chunk.
    """
    cumulative = torch.log(alpha).cumsum(-1)
    decay = torch.exp(cumulative.unsqueeze(-1) - cumulative.unsqueeze(-2))
    from_initial = torch.exp(cumulative)
    key_products = k @ k.transpose(-1, -2)
    lower = torch.tril(beta.unsqueeze(-1) * decay * key_products, diagonal=-1)
    identity = torch.eye(q.shape[-2], dtype=q.dtype)
    rhs = beta.unsqueeze(-1) * (v - from_initial.unsqueeze(-1) * (k @ state))
    # The validation environment's PyTorch omits CPU LAPACK. A strictly lower
    # triangular CxC matrix has A**C == 0, so this finite polynomial gives the
    # exact inverse of I+A without requiring another optional dependency.
    inverse, power = identity - lower, lower @ lower
    exponent = 2
    while exponent < q.shape[-2]:
        inverse = inverse @ (identity + power)
        power = power @ power
        exponent *= 2
    residuals = inverse @ rhs
    scores = torch.tril(decay * (q @ k.transpose(-1, -2)))
    output = (from_initial.unsqueeze(-1) * (q @ state) + scores @ residuals) * scale
    end_decay = torch.exp(cumulative[:, -1:] - cumulative)
    final_state = from_initial[:, -1, None, None] * state + k.transpose(-1, -2) @ (end_decay.unsqueeze(-1) * residuals)
    return output, final_state


def check_prefill(q, k, v, alpha, beta, initial_state, output, final_state, endpoints):
    """Check all query outputs and final states without a token-by-token GPU oracle."""
    q, k, v = (x.detach().float().cpu()[0] for x in (q, k, v))
    alpha, beta = (x.detach().float().cpu()[0] for x in (alpha, beta))
    initial_state = initial_state.detach().float().cpu().transpose(-1, -2)
    actual_output = output.cpu()[0]
    heads = v.shape[1]
    q = q.repeat_interleave(heads // q.shape[1], dim=1)
    k = k.repeat_interleave(heads // k.shape[1], dim=1)
    start = 0
    for sequence, end in enumerate(endpoints):
        state = initial_state[sequence].clone()
        for begin in range(start, end, 64):
            stop = min(begin + 64, end)
            expected, state = prefill_chunk(
                q[begin:stop].transpose(0, 1),
                k[begin:stop].transpose(0, 1),
                v[begin:stop].transpose(0, 1),
                alpha[begin:stop].transpose(0, 1),
                beta[begin:stop].transpose(0, 1),
                state,
                q.shape[-1] ** -0.5,
            )
            torch.testing.assert_close(actual_output[begin:stop], expected.transpose(0, 1).to(output.dtype), rtol=0.02, atol=0.02)
        torch.testing.assert_close(final_state[sequence].cpu(), state.transpose(-1, -2), rtol=0.02, atol=0.02)
        start = end
