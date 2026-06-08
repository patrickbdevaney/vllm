# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DroPE: drop RoPE beyond the native context for long-context extension.

For positions >= ``original_max_position_embeddings`` the rotary embedding is the
identity (cos=1, sin=0); within the native window it is standard RoPE, unchanged.
This is motivated by GDN / Mamba-2 hybrid models: the recurrent layers already carry
positional information, so applying out-of-distribution RoPE rotations on the (few)
attention layers beyond the trained context hurts long-range recall. Dropping the
rotation there (NoPE-style) lets the recurrent state supply position instead.

The "drop" is baked entirely into the precomputed cos/sin cache at init time, so the
forward pass is the standard, unconditional rotary apply inherited from
``RotaryEmbedding`` -- structurally identical to every other rope_type and therefore
compatible with CUDA-graph capture. Because the cache rows below the native context
are left untouched, output within the native window is bitwise-identical to the base
RoPE / a YaRN run built at the same ``max_position_embeddings`` (same cache shape ->
same compiled graph -> no recompilation).
"""
import torch

from .base import RotaryEmbedding


class DroPERotaryEmbedding(RotaryEmbedding):
    """RoPE that is identity beyond ``original_max_position_embeddings``.

    The cache is built at the (extended) ``max_position_embeddings`` exactly like the
    base class, then every row at or beyond the native context is overwritten with the
    identity rotation (cos=1, sin=0). No forward override -- the cache content *is* the
    implementation.
    """

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        is_neox_style: bool,
        dtype: torch.dtype,
        original_max_position_embeddings: int,
    ) -> None:
        self.original_max_position_embeddings = original_max_position_embeddings
        super().__init__(
            head_size, rotary_dim, max_position_embeddings, base, is_neox_style, dtype
        )
        self._apply_drop(self.cos_sin_cache)
        cache_bf16 = getattr(self, "cos_sin_cache_bf16", None)
        if cache_bf16 is not None:
            self._apply_drop(cache_bf16)

    def _apply_drop(self, cache: torch.Tensor) -> None:
        """Overwrite rows >= native with identity rotation.

        ``cos_sin_cache`` is ``cat((cos, sin), dim=-1)`` (see
        ``RotaryEmbeddingBase._compute_cos_sin_cache``), so the first half is cos and
        the second half is sin. Identity rotation is cos=1, sin=0.
        """
        n = self.original_max_position_embeddings
        if n >= cache.shape[0]:
            # Native covers the whole cache -> nothing to drop (no extension).
            return
        half = cache.shape[-1] // 2
        with torch.no_grad():
            cache[n:, :half] = 1.0  # cos -> 1
            cache[n:, half:] = 0.0  # sin -> 0
