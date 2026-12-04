from typing import Optional, Tuple

import torch
import flash_mla_cuda as _backend

NATIVE_FP8_CHANNELWISE_OUTPUT = bool(
    getattr(_backend, 'supports_native_fp8_channelwise_output', False)
)


NATIVE_FP8_ROTATED_QUERY = bool(getattr(_backend, "supports_native_fp8_rotated_query", False))
NATIVE_FP8_PREPARED_ROWS = hasattr(_backend, "fused_norm_rope_attn_rope_cast_decode_fp8_rows")


class NativeFP8SparseRows:
    """A snapshot of one selection for sequential H64 attention layers.

    Create a fresh instance when row IDs, lengths, or either pool's shape
    changes. Individual layers may supply different Q and KV contents.
    Within a CUDA graph the first decode refreshes the snapshot on replay.
    If shared across streams, order the consumer after the first decode.
    """
    def __init__(self):
        self.tensor: Optional[torch.Tensor] = None


def native_fp8_capture_id(q: torch.Tensor) -> int:
    """Return the active CUDA graph capture ID, or zero during eager execution."""
    return _backend.native_fp8_capture_id(q)


def prefill(
    enable_q_norm: bool,
    rms_norm_eps: float,

    token_positions: torch.Tensor,
    is_rope_neox_style: bool,
    rope_dim: int,
    cos_sin_cache: torch.Tensor,

    n_wv_group: int,
    num_per_channels: int,
    use_tma_aligned_col_major_sf: bool,
    round_sf: bool,
    use_packed_ue8m0: bool,

    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    A fused kernel for Q Norm + Q RoPE + Core Attn (sparse attention) + O RoPE + O cast to FP8, for DeepSeek-V4.1
    Only support PPU sm80 / sm89 architectures.

    Args (Norm):
        enable_q_norm: bool, whether to apply Q RMSNorm
        rms_norm_eps: float. EPS for RMSNorm

    Args (RoPE):
        token_positions: [s_q], int32
        is_rope_neox_style: must be False now
        rope_dim: int32, must be 64 now
        cos_sin_cache: [num_positions, rope_dim], float32

    Args (Cast):
        n_wv_group: n_wv_group during o projection
        num_per_channels: quantization granularity, must be 32
        use_tma_aligned_col_major_sf: must be True
        round_sf: must be True
        use_packed_ue8m0: must be True

    Args (Core Attn):
        q: [s_q, h_q, d_qk], bfloat16
        kv: [s_kv, h_kv, d_qk], bfloat16
        indices: [s_q, h_kv, topk], int32. Invalid indices should be set to < 0, or >= s_kv
        sm_scale: float, scaling factor for attention scores
        d_v: value dimension, must be 512
        attn_sink: optional, [h_q], float32.
            If attn_sink is provided, when computing output, output will be additionally multiplied by exp(lse) / (exp(lse) + exp(attn_sink)).
            +-inf in attn_sink will be handled normally (i.e., -inf has no effect, +inf will make corresponding output all zeros). This has no effect on lse and max_logits.
        topk_length: optional, [s_q], int32. If provided, the i-th q token will only attend to k tokens specified by indices[i, :, :topk_length[i]], ignoring later k tokens (even if provided in indices). This parameter is mainly used for variable-length topk attention scenarios, such as using sparse attention to simulate causal attention.
            In extremely rare cases (topk_length provided, there is a valid topk index between topk_length[i] ~ s_kv, and that topk index points to a k token containing NaN), operator output will contain NaN, so please avoid this situation.

    Returns:
        - out_fp8: [s_q, n_wv_group, wv_group_size * d_v], fp8_e4m3, quantized attention result (wv_group_size = h_q / n_wv_group)
        - out_sf: [s_q, n_wv_group, wv_group_size * d_v / (32*4)], int32, scaling factor. Always stored in the per-32 scaled format (num_per_channels is always 32)
        - max_logits:  [s_q, h_q], float
        - lse: [s_q, h_q], float
        If a q token does not attend to any k token, then max_logits is -inf, lse is +inf, out is all zeros.
    """
    results = _backend.fused_norm_rope_attn_rope_cast_fwd(
        q, kv, indices, sm_scale, d_v, attn_sink, topk_length,

        enable_q_norm, rms_norm_eps, token_positions, is_rope_neox_style, rope_dim, cos_sin_cache,

        n_wv_group, num_per_channels, use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0
    )
    out_fp8, out_sf, max_logits, lse = results
    return out_fp8, out_sf, max_logits, lse


def decode(
    enable_q_norm: bool,
    rms_norm_eps: float,

    token_positions: torch.Tensor,
    is_rope_neox_style: bool,
    rope_dim: int,
    cos_sin_cache: torch.Tensor,

    n_wv_group: int,
    num_per_channels: int,
    use_tma_aligned_col_major_sf: bool,
    round_sf: bool,
    use_packed_ue8m0: bool,

    q: torch.Tensor,
    k_cache: torch.Tensor,
    indices_in_kvcache: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    extra_k_cache: Optional[torch.Tensor] = None,
    extra_indices_in_kvcache: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
    use_fp8_compute: bool = False,
    q_scale: float = 1.0,
    kv_scale: float = 1.0,
    sparse_rows: Optional[NativeFP8SparseRows] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fused Decoding kernel: Q Norm + Q RoPE + Core Attn (decode, with paged FP8 KV cache) + O RoPE + O cast to FP8, for DeepSeek-V4.1
    Only support PPU sm80 / sm89 architectures.

    The s_q token axis flattens requests and their verify positions; there is
    no separate request-batch axis in the tensor shapes below.

    Args (Norm):
        enable_q_norm: bool, whether to apply Q RMSNorm
        rms_norm_eps: float. EPS for RMSNorm

    Args (RoPE):
        token_positions: [s_q], int32
        is_rope_neox_style: must be False now
        rope_dim: int32, must be 64 now
        cos_sin_cache: [num_positions, rope_dim], float32

    Args (Cast):
        n_wv_group: n_wv_group during o projection
        num_per_channels: 32 for UE8M0 output; native FP8 compute also accepts
            4096 for one FP32 scale per token/WV group.
        use_tma_aligned_col_major_sf: True for 32, False for 4096
        round_sf: True for 32, False for 4096
        use_packed_ue8m0: True for 32, False for 4096

    Args (Core Attn):
        q: Projected bfloat16 [s_q, h_q, d_qk], permuted by permute_q_b_proj.
            Native verify also accepts post-RoPE E4M3 [s_q, 32, 64, 16],
            indexed by token, dimension // 16, head, dimension % 16. Its
            producer must apply BF16 rounding before and after Q RoPE and
            quantize with scalar scale 1. This form requires more than 16
            tokens, disabled Q normalization, flat KV pools, at most 768
            padded entries, and num_per_channels=4096.
            On M890P, eligible SWA128 plus top-512 verify shapes use
            guarded probabilities with exponent headroom by default.
            Eligible mixed and standalone SWA128 shapes use FP16 PV
            accumulation. Set FLASHMLA_NATIVE_FP8_GUARDED_SOFTMAX to "strict"
            for the original probability rounding and FP32 PV or "0" to
            disable guarded quantization. FLASHMLA_NATIVE_FP8_HALF_PV
            defaults to "all" and accepts "1" for mixed layers only or "0"
            for FP32 PV. All modes use the supplied scalar Q and KV scales.
        k_cache: [num_blocks, page_block_size, h_kv, bytes_per_token], fp8_e4m3 (or int8/uint8). h_kv must be 1. Paged quantized KV cache. The format is
            detected from bytes_per_token: 528 (V4.1 fp8) or 288 (V4.1 with fp4 e2m1 + per-16 e4m3 scales; only valid for `extra_k_cache`).
            Each token stores its raw data followed by its scales. See tests/quant.py for the layouts
        indices_in_kvcache: [s_q, topk], int32. Page-relative KV token indices
        sm_scale: float, scaling factor for attention scores
        d_v: value dimension, must be 512
        attn_sink: optional, [h_q], float32. Per-head attention sink bias
        topk_length: optional, [s_q], int32. Actual valid topk count of the request
        extra_k_cache: optional, [extra_num_blocks, extra_page_block_size, h_kv, bytes_per_token]. Secondary paged KV cache; it uses the fp8_e4m3 format of `k_cache`, or the fp4 e2m1 / per-16 e4m3 format (288 bytes per token), which is only allowed here
        extra_indices_in_kvcache: optional, [s_q, extra_topk], int32. Indices into the extra KV cache
        extra_topk_length: optional, [s_q], int32. Actual valid extra topk count of the request
        use_fp8_compute: opt in to native E4M3 QK/PV on PPU0015. This path
            accepts raw E4M3 caches with 512 elements per row in both pools;
            each pool is padded to 64 entries, up to 2176 combined entries.
            Q is converted on chip after RoPE. Output retains the Mega WV-group
            permutation. The default uses per-32 UE8M0 output scales; native
            compute also accepts num_per_channels=4096 with all three output
            format flags False, returning row-major FP32 [s_q,n_wv_group,1]
            scales for direct channelwise WO-A consumption.
        q_scale, kv_scale: scalar dequantization scales for native FP8 compute,
            default 1.0. Both KV pools share kv_scale. Q is divided by q_scale
            before E4M3 conversion; RMSNorm remains a per-head score multiplier.
            Tensor/block scales are unsupported. BF16 compute uses the packed
            cache scales and requires these arguments to retain their defaults.

    Returns:
        - out_fp8: [s_q, n_wv_group, wv_group_size * d_v], fp8_e4m3, quantized attention result (wv_group_size = h_q / n_wv_group)
        - out_sf: int32 [s_q,n_wv_group,32] packed UE8M0 for num_per_channels=32;
            FP32 [s_q,n_wv_group,1] for native num_per_channels=4096.
        - lse: [s_q, h_q], float
    """
    if not use_fp8_compute and (q_scale != 1.0 or kv_scale != 1.0):
        raise ValueError("q_scale/kv_scale apply only to native FP8 compute")
    scale_args = (q_scale, kv_scale) if use_fp8_compute else ()
    backend_decode = (_backend.fused_norm_rope_attn_rope_cast_decode_fp8
                      if use_fp8_compute else _backend.fused_norm_rope_attn_rope_cast_decode)
    if sparse_rows is not None:
        if not use_fp8_compute or num_per_channels != 4096:
            raise ValueError("Sparse row snapshots require native FP8 channelwise decode")
        backend_decode = _backend.fused_norm_rope_attn_rope_cast_decode_fp8_rows
        scale_args += (sparse_rows.tensor,)
    result = backend_decode(
        q, k_cache, indices_in_kvcache, sm_scale, d_v,
        attn_sink, topk_length,
        extra_k_cache, extra_indices_in_kvcache, extra_topk_length,
        enable_q_norm, rms_norm_eps, token_positions, is_rope_neox_style, rope_dim, cos_sin_cache,
        n_wv_group, num_per_channels, use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0,
        *scale_args
    )
    if sparse_rows is not None:
        sparse_rows.tensor = result[3]
    return result[0], result[1], result[2]


def permute_q_b_proj(
    weight_and_sf: Tuple[torch.Tensor, torch.Tensor],
    h_q: int,
    d_q: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Permute the layout of the q_b_proj weight and its scale factors into the layout required by
    fused_norm_rope_attn_rope_cast_fwd / fused_norm_rope_attn_rope_cast_decode.

    Args:
        weight_and_sf: (q_b_proj, q_b_sf), where
        - q_b_proj: [h_q*d_q, q_lora_rank], fp8_e4m3, the weight in its original layout
        - q_b_sf: [h_q*d_q, q_lora_rank/(gran*4)], int32, the scale factors in their original layout (DeepGeMM format, i.e. contiguous on the first dim).
            gran = q_lora_rank / (4 * q_b_sf.size(1)) and must be 32 or 128
        h_q: int, the number of Q heads
        d_q: int, the Q head dimension

    Returns:
        - q_b_proj_permuted: [h_q*d_q, q_lora_rank], fp8_e4m3
        - scale_factors_permuted: [h_q*d_q, q_lora_rank/(gran*4)], int32 (with the same gran as q_b_sf)
    """
    return tuple(_backend.permute_q_b_proj(weight_and_sf[0], weight_and_sf[1], h_q, d_q))


def permute_wv_proj(
    weight_and_sf: Tuple[torch.Tensor, torch.Tensor],
    wv_group_size: int,
    d_o: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Permute the layout of the wv_proj weight and its scale factors into the layout required by
    fused_norm_rope_attn_rope_cast_fwd / fused_norm_rope_attn_rope_cast_decode.
    Note: the input scale granularity must be 32, and the output scale granularity is always 32.

    Args:
        weight_and_sf: (wv_proj, wv_sf), where
        - wv_proj: [n_wv_group, d_proj_out, wv_group_size * d_o], fp8_e4m3, the weight in its original layout
            (n_wv_group = wv_proj.size(0) and d_proj_out = wv_proj.size(1))
        - wv_sf: [n_wv_group, d_proj_out, (wv_group_size * d_o)/32/4], int32, the scale factors in their original layout (DeepGeMM format, i.e. contiguous on the second dim)
        wv_group_size: int, the number of O heads per WV group
        d_o: int, the O head dimension

    Returns:
        - wv_proj_permuted: the same shape as wv_proj, fp8_e4m3
        - scale_factors_permuted: [n_wv_group, d_proj_out, (wv_group_size * d_o)/32/4], int32
    """
    return tuple(_backend.permute_wv_proj(weight_and_sf[0], weight_and_sf[1], wv_group_size, d_o))
