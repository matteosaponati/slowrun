#!/usr/bin/env python3
"""Estimate Tiny-track model parameters and scheduled FLOPs/token.

This mirrors the lightweight accounting in tiny/train.py without importing
torch, Triton, or CUDA kernels, so it can run locally as a pre-GPU smoke check.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass


PADDED_VOCAB = 50304
SEQ_LEN = 2048
WINDOW_PATTERN = "SSSL"


@dataclass(frozen=True)
class Stage:
    start_frac: float
    end_frac: float
    iterations: int


def has_ve(layer_idx: int, n_layer: int) -> bool:
    return layer_idx % 2 == (n_layer - 1) % 2


def hidden_dim(n_embd: int) -> int:
    return 256 * ((8 * n_embd // 3 + 255) // 256)


def avg_causal_attended_keys(window: int, seq_len: int = SEQ_LEN) -> float:
    if window < 0 or window >= seq_len - 1:
        return (seq_len + 1) / 2
    max_keys = min(window + 1, seq_len)
    return max_keys - max_keys * (max_keys - 1) / (2 * seq_len)


def window_sizes(n_layer: int, seq_len: int = SEQ_LEN) -> list[tuple[int, int]]:
    long_w, short_w = seq_len, seq_len // 2
    sizes = []
    for i in range(n_layer):
        char = WINDOW_PATTERN[i % len(WINDOW_PATTERN)].upper()
        sizes.append((long_w if char == "L" else short_w, 0))
    sizes[-1] = (long_w, 0)
    return sizes


def iteration_stages(min_iterations: int, max_iterations: int, transition_ratio: float) -> list[Stage]:
    transition_duration = min(max(transition_ratio, 0.0), 1.0)
    if min_iterations == max_iterations or transition_duration >= 1.0 - 1e-9:
        return [Stage(0.0, 1.0, max_iterations)]
    if transition_duration <= 1e-9:
        return [Stage(0.0, 1.0, min_iterations)]
    transition_start = 1.0 - transition_duration
    return [
        Stage(0.0, transition_start, min_iterations),
        Stage(transition_start, 1.0, max_iterations),
    ]


def count_params(n_layer: int, n_embd: int, n_head: int) -> dict[str, int]:
    if n_embd % n_head != 0:
        raise ValueError("n_embd must be divisible by n_head")
    n_kv_head = n_head
    head_dim = n_embd // n_head
    kv_dim = n_kv_head * head_dim
    mlp_hidden = hidden_dim(n_embd)

    transformer = PADDED_VOCAB * n_embd
    transformer_h = 0
    ve_gate = 0
    attn_gate = 0
    for layer_idx in range(n_layer):
        # c_q, c_k, c_v, c_proj, all bias-free.
        transformer_h += 4 * n_embd * n_embd
        if has_ve(layer_idx, n_layer):
            transformer_h += 32 * n_kv_head
            ve_gate += 32 * n_kv_head
        transformer_h += 12 * n_head
        attn_gate += 12 * n_head
        # SwiGLU MLP: c_gate, c_fc, c_proj.
        transformer_h += 3 * n_embd * mlp_hidden
    transformer += transformer_h

    ve_projs = sum(
        n_embd * kv_dim
        for layer_idx in range(n_layer)
        if has_ve(layer_idx, n_layer)
    )
    lm_head = n_embd * PADDED_VOCAB
    resid_lambdas = n_layer
    x0_lambdas = n_layer
    skip_weights = n_layer // 2
    xsa_alphas = n_layer * n_head
    total = (
        transformer
        + ve_projs
        + lm_head
        + resid_lambdas
        + x0_lambdas
        + skip_weights
        + xsa_alphas
    )
    shared_recurrent = transformer_h + ve_projs
    excluded_non_matmul = (
        PADDED_VOCAB * n_embd
        + resid_lambdas
        + x0_lambdas
        + skip_weights
        + xsa_alphas
    )
    extra_nonshared = total - excluded_non_matmul - shared_recurrent
    return {
        "total": total,
        "transformer": transformer_h,
        "embedding": PADDED_VOCAB * n_embd,
        "value_embeds": ve_projs,
        "lm_head": lm_head,
        "other": total - transformer_h - ve_projs - lm_head,
        "shared_recurrent": shared_recurrent,
        "excluded_non_matmul": excluded_non_matmul,
        "extra_nonshared": extra_nonshared,
        "ve_gate": ve_gate,
        "attn_gate": attn_gate,
        "mlp_hidden": mlp_hidden,
    }


def flops_per_token(n_layer: int, n_embd: int, n_head: int, iterations: int) -> float:
    params = count_params(n_layer, n_embd, n_head)
    q = n_embd // n_head
    attn_flops = iterations * sum(
        12 * n_head * q * avg_causal_attended_keys(w[0])
        for w in window_sizes(n_layer)
    )
    effective_params = params["extra_nonshared"] + iterations * params["shared_recurrent"]
    return 6 * effective_params + attn_flops


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_layer", type=int, default=16)
    parser.add_argument("--n_embd", type=int, default=288)
    parser.add_argument("--n_head", type=int, default=6)
    parser.add_argument("--min-iterations", type=int, default=1)
    parser.add_argument("--num-iterations", type=int, default=2)
    parser.add_argument("--iteration-transition-ratio", type=float, default=0.3)
    parser.add_argument("--baseline-flops", type=float, default=2.190417e9)
    parser.add_argument("--target-ratio", type=float, default=0.125)
    args = parser.parse_args()

    stages = iteration_stages(
        args.min_iterations,
        args.num_iterations,
        args.iteration_transition_ratio,
    )
    by_iteration = {
        stage.iterations: flops_per_token(args.n_layer, args.n_embd, args.n_head, stage.iterations)
        for stage in stages
    }
    avg_flops = sum(
        (stage.end_frac - stage.start_frac) * by_iteration[stage.iterations]
        for stage in stages
    )
    params = count_params(args.n_layer, args.n_embd, args.n_head)
    target_flops = args.baseline_flops * args.target_ratio
    output = {
        "n_layer": args.n_layer,
        "n_embd": args.n_embd,
        "n_head": args.n_head,
        "head_dim": args.n_embd // args.n_head,
        "params": params,
        "stages": [stage.__dict__ for stage in stages],
        "flops_per_token_by_iterations": by_iteration,
        "average_scheduled_flops_per_token": avg_flops,
        "baseline_flops_per_token": args.baseline_flops,
        "target_ratio": args.target_ratio,
        "target_flops_per_token": target_flops,
        "actual_ratio_vs_baseline": avg_flops / args.baseline_flops,
        "actual_ratio_vs_target": avg_flops / target_flops,
    }
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
