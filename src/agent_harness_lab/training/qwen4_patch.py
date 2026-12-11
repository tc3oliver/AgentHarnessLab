"""Train Qwen4-35B-A3B with TRL's tree packing: the dense approximation (option 0 of the feasibility study).

Qwen4's full-attention layers select at most `indexer_budget` tokens per query with a learned indexer (QSA).
Tree packing runs attention through a varlen FlashAttention call that takes neither a mask nor indices, along
each sample's own tree path. Patches:

- skip the indexer in a tree-packed forward, so those layers attend densely over their whole causal path. The
  attention function ignores the mask and the indices anyway; left to run, the indexer scores the packed row
  as one sequence (tens of GB of work at 32k) for nothing. Below the budget (2048 tokens) sparse and dense
  attention are the same function; above it the dense one differs from the engine's sparse one by a measured
  bias;
- run the per-layer-embedding (PLE) short convolution along each sample's tree path with its dilation. TRL's
  tree convolution takes no dilation (it lands in its `**tree` keywords and is dropped), which would silently
  convolve neighbouring tokens instead of every third one;
- count what tree packing cannot fix in PLE: the n-gram context of a segment's first tokens is read from the
  neighbouring segment of the packed row, not from the sample's own past (`Stats`, logged).

`apply()` patches the classes of `transformers` (>= 5.26, with `USE_HUB_KERNELS=NO` when offline) and must run
before the first forward; it is idempotent. Nothing here imports torch or transformers at module level.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

_APPLIED = False
LOG_EVERY = 200
"""One log line per this many PLE forwards (one per micro-batch; gradient checkpointing repeats it)."""


class Stats:
    """What the PLE n-gram context took from a neighbouring segment since `apply()`."""

    forwards = 0
    segment_boundaries = 0
    context_tokens = 0
    """Tokens whose n-gram context (up to `ngram_size - 1` previous ids) may come from another sample."""

    @classmethod
    def record(cls, segments: int, ngram_size: int) -> bool:
        """Count a tree-packed forward of `segments` segments; True when it should be logged."""
        boundaries = max(segments - 1, 0)
        cls.forwards += 1
        cls.segment_boundaries += boundaries
        cls.context_tokens += boundaries * (ngram_size - 1)
        return cls.forwards == 1 or cls.forwards % LOG_EVERY == 0

    @classmethod
    def reset(cls) -> None:
        cls.forwards = cls.segment_boundaries = cls.context_tokens = 0

    @classmethod
    def line(cls) -> str:
        per = cls.context_tokens / cls.forwards if cls.forwards else 0.0
        return (
            f"qwen4 PLE n-gram context across segments: {cls.forwards} forwards, "
            f"{cls.segment_boundaries} segment boundaries, {cls.context_tokens} tokens with a possibly "
            f"foreign context ({per:.1f} per forward)"
        )


def tree_conv_sources(cu_seqlens: Any, parents: Any, n_tokens: int, width: int, dilation: int = 1) -> Any:
    """For each token the packed positions of its `width` taps `0, d, 2d, ...` back along its root path.

    -1 marks a tap before the root. `cu_seqlens` are the segment offsets of the packed row; `parents[i]` is
    the segment that segment `i` continues (-1 for a root). With `dilation=1` this is the table TRL's
    `tree_causal_conv1d` builds.
    """
    import torch

    cu_seqlens = cu_seqlens.long()
    parents = parents.long()
    tokens = torch.arange(n_tokens, device=cu_seqlens.device)
    segment = torch.arange(parents.numel(), device=tokens.device).repeat_interleave(
        cu_seqlens[1:] - cu_seqlens[:-1], output_size=n_tokens
    )
    previous = torch.where(tokens == cu_seqlens[segment], cu_seqlens[parents + 1][segment] - 1, tokens - 1)
    taps = [tokens]
    for _ in range(width - 1):
        source = taps[-1]
        for _ in range(dilation):
            source = torch.where(source >= 0, previous[source.clamp(min=0)], -1)
        taps.append(source)
    return torch.stack(taps, dim=1).int()


def tree_causal_conv1d_dilated(
    hidden_states: Any,
    weight: Any,
    bias: Any = None,
    activation: str | None = None,
    dilation: int = 1,
    **tree: Any,
) -> Any:
    """TRL's tree convolution (`(1, channels, tokens)` in and out) with a dilation; Triton kernel."""
    from trl.kernels.tree_gated_delta_rule import TreeConv1d

    cu_seqlens = tree["tree_cu_seqlens_q"]
    sources = tree_conv_sources(
        cu_seqlens, tree["tree_segment_parents"], hidden_states.shape[-1], weight.shape[-1], dilation
    )
    return TreeConv1d.apply(hidden_states, weight, bias, sources, cu_seqlens, activation in ("silu", "swish"))


def _skip_indexer(original):
    def forward(self, *args, **kwargs):
        if "tree_kv_index" in kwargs or kwargs.get("attention_mask") is None:
            return None  # tree packing: the attention function walks each sample's own path, dense
        return original(self, *args, **kwargs)

    return forward


def _topk_mask(original):
    def build(config, *, topk_indices, **kwargs):
        if topk_indices is None:
            return None
        return original(config, topk_indices=topk_indices, **kwargs)

    return build


def _tree_short_conv(original):
    def short_conv(self, hidden_states, cache, **kwargs):
        if cache is not None or "tree_segment_parents" not in kwargs:
            return original(self, hidden_states, cache, **kwargs)
        out = tree_causal_conv1d_dilated(
            hidden_states.transpose(1, 2),
            self.conv1d.weight.squeeze(1),
            self.conv1d.bias,
            "silu",
            self.conv1d.dilation[0],
            **kwargs,
        )
        return out.transpose(1, 2)

    return short_conv


def _counted_ngrams(original):
    def forward(self, input_ids, cache, **kwargs):
        cu_seqlens = kwargs.get("tree_cu_seqlens_q")
        if cu_seqlens is not None and Stats.record(cu_seqlens.numel() - 1, self.ngram_size):
            logger.info(Stats.line())
        return original(self, input_ids, cache, **kwargs)

    return forward


def apply() -> None:
    """Patch `transformers`' Qwen4 modeling for tree-packed training; safe to call twice."""
    global _APPLIED
    if _APPLIED:
        return
    from transformers.models.qwen4_moe import modeling_qwen4_moe as modeling

    modeling.Qwen4MoeTextQSAIndexer.forward = _skip_indexer(modeling.Qwen4MoeTextQSAIndexer.forward)
    modeling.build_attention_mask_from_topk = _topk_mask(modeling.build_attention_mask_from_topk)
    modeling.Qwen4MoeTextPLELayer._short_conv = _tree_short_conv(modeling.Qwen4MoeTextPLELayer._short_conv)
    ngram = modeling.Qwen4MoeTextNGramEmbedding
    ngram.forward = _counted_ngrams(ngram.forward)
    _APPLIED = True
    logger.info("qwen4 tree-packing patches applied: dense attention, dilated PLE tree convolution")
