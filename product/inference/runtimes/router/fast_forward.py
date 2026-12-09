"""A faster forward for router-1's backbone that gives the same features.

Four changes, chosen with ROUTER_FAST_FORWARD (comma-separated; all four by default, "off"
keeps the stock forward):

- nomask: run the right-padded batch without the padding mask. Padding sits after each
  sequence's last real token, and attention and the Gated DeltaNet recurrence are causal, so
  real tokens never see padding. Without a mask, SDPA uses its flash kernels with GQA instead
  of a materialised mask and repeated K/V.
- lastlayer: the last decoder layer (full attention) computes keys and values for every token,
  but the query, attention, output gate, output projection and MLP only at each sequence's
  last real token, the only position the feature reads.
- fusedconv: the Gated DeltaNet short convolution (transpose copy, depthwise conv, SiLU,
  transpose back, q/k/v copies) runs as one CUDA kernel with PyTorch's exact arithmetic
  (gdn_conv.py).
- graphs: one CUDA graph per (rows, padded width) class up to GRAPH_MAX_TOKENS, captured during
  warmup and replayed instead of launching every kernel from Python. Needs nomask, because
  building the mask syncs with the host.

The changed layers mirror transformers 5.23.0's Qwen3.5 code line by line, so any other
transformers version keeps the stock forward.
"""

from __future__ import annotations

import copy
import logging
import os

log = logging.getLogger("router.fast_forward")

KNOWN_FLAGS = frozenset({"nomask", "lastlayer", "fusedconv", "graphs"})
DEFAULT_FLAGS = "nomask,lastlayer,fusedconv,graphs"
# CUDA graphs only for batches up to this many padded tokens (the micro-batcher's own cap);
# a longer lone prompt runs eagerly.
GRAPH_MAX_TOKENS = 8192
MIRRORED_TRANSFORMERS = "5.23.0"


def parse_flags(spec: str | None) -> frozenset[str]:
    spec = DEFAULT_FLAGS if spec is None else spec
    if spec.strip().lower() in ("", "0", "off"):
        return frozenset()
    names = {part.strip() for part in spec.split(",") if part.strip()}
    unknown = names - KNOWN_FLAGS
    if unknown:
        raise ValueError(f"unknown ROUTER_FAST_FORWARD flags: {sorted(unknown)}")
    if "graphs" in names and "nomask" not in names:
        raise ValueError("graphs needs nomask: building the padding mask syncs with the host")
    return frozenset(names)


def build(lm, pad_id: int, device):
    """The fast forward for this backbone, or None to keep the stock one."""
    flags = parse_flags(os.environ.get("ROUTER_FAST_FORWARD"))
    if not flags or not str(device).startswith("cuda"):
        return None
    import transformers

    if transformers.__version__ != MIRRORED_TRANSFORMERS:
        log.warning("fast_forward_off transformers=%s mirrored=%s", transformers.__version__, MIRRORED_TRANSFORMERS)
        return None
    forward = make_forward(lm, pad_id, device, flags)
    forward.flags = "+".join(sorted(flags))
    log.info("fast_forward flags=%s", forward.flags)
    return forward


def graph_classes(shapes, max_batch, max_batch_tokens, pad_multiple, long_width, fill_rows_tokens):
    """Warmup shapes for a graphed forward: every (rows, width) class a pass can take within the
    graph budget, then the runtime's own shapes.

    The runtime's own warmup visits only power-of-two widths (enough for Triton autotune, which
    keys on batch size), but a CUDA graph is per exact shape, and traffic pads to any multiple of
    pad_multiple. Capturing every class at startup keeps captures off the serving path.
    """
    classes, rows = [], 1
    while rows <= max_batch:
        for width in range(pad_multiple, long_width + 1, pad_multiple):
            if rows * width <= min(GRAPH_MAX_TOKENS, max(max_batch_tokens, fill_rows_tokens)):
                classes.append((rows, width))
        rows *= 2
    seen = set(classes)
    return classes + [shape for shape in shapes if shape not in seen]


def make_forward(lm, pad_id: int, device, flags: frozenset[str]):
    import torch

    use_mask = "nomask" not in flags
    trim_last_layer = "lastlayer" in flags
    fused_conv = "fusedconv" in flags
    if fused_conv or trim_last_layer:
        import transformers

        if transformers.__version__ != "5.23.0":  # both mirror 5.23.0's Qwen3.5 code line by line
            raise RuntimeError(f"fast_forward mirrors transformers 5.23.0, found {transformers.__version__}")
    prefix_model = _prefix_model(lm) if trim_last_layer else None
    if "graphs" in flags and use_mask:
        raise ValueError("graphs needs nomask: building the padding mask syncs with the host")

    def right_padded(sequences, width):
        ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(sequences), width), dtype=torch.long)
        for row, seq in enumerate(sequences):
            ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[row, : len(seq)] = 1
        return ids, mask

    no_masks = {"full_attention": None, "linear_attention": None}

    def features(ids, attention_mask, last):
        if fused_conv:
            with _fused_gdn_layers(lm):
                return plain_features(ids, attention_mask, last)
        return plain_features(ids, attention_mask, last)

    def plain_features(ids, attention_mask, last):
        if attention_mask is None:
            attention_mask = no_masks
        rows = torch.arange(ids.shape[0], device=ids.device)
        if not trim_last_layer:
            states = lm(input_ids=ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
            return states[rows, last].float()
        hidden = prefix_model(input_ids=ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
        return _last_token_layer(lm, hidden, rows, last).float()

    @torch.inference_mode()
    def forward(sequences, width):
        ids, mask = right_padded(sequences, width)
        ids = ids.to(device, non_blocking=True)
        attention_mask = mask.to(device, non_blocking=True) if use_mask else None
        last = torch.tensor([len(seq) - 1 for seq in sequences], device=device)
        return features(ids, attention_mask, last)

    if "graphs" not in flags:
        return forward
    return _graphed(forward, features, right_padded, device)


def _graphed(eager_forward, features, right_padded, device):
    """Replay one CUDA graph per (rows, width) class instead of launching every kernel.

    A class is captured the first time it is seen (the runtime's warmup visits every
    class before serving). Inputs are copied into the graph's static tensors; the
    output is cloned out before the next replay can overwrite it.
    """
    import torch

    graphs = {}
    pool = torch.cuda.graph_pool_handle()
    side = torch.cuda.Stream(device)  # one warmup stream for every capture (memory is cached per stream)

    def capture(rows, width):
        static_ids = torch.zeros((rows, width), dtype=torch.long, device=device)
        static_last = torch.zeros(rows, dtype=torch.long, device=device)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side):
            for _ in range(2):  # Triton autotune and lazy init happen here, not during capture
                features(static_ids, None, static_last)
        torch.cuda.current_stream(device).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool):
            static_out = features(static_ids, None, static_last)
        return graph, static_ids, static_last, static_out

    @torch.inference_mode()
    def forward(sequences, width):
        rows = len(sequences)
        if rows * width > GRAPH_MAX_TOKENS:
            return eager_forward(sequences, width)
        key = (rows, width)
        if key not in graphs:
            log.info("graph_capture rows=%d width=%d", rows, width)
            graphs[key] = capture(rows, width)
        graph, static_ids, static_last, static_out = graphs[key]
        ids, _ = right_padded(sequences, width)
        static_ids.copy_(ids, non_blocking=True)
        static_last.copy_(torch.tensor([len(seq) - 1 for seq in sequences]), non_blocking=True)
        graph.replay()
        return static_out.clone()

    forward.graph_count = lambda: len(graphs)
    return forward


class _fused_gdn_layers:
    """Within the block, every Gated DeltaNet layer of `lm` runs `_fused_gdn_forward`."""

    def __init__(self, lm):
        self.modules = [layer.linear_attn for layer in lm.layers if hasattr(layer, "linear_attn")]

    def __enter__(self):
        import types

        for module in self.modules:
            module.forward = types.MethodType(_fused_gdn_forward, module)

    def __exit__(self, *exc):
        for module in self.modules:
            del module.forward  # back to the class's own forward


def _fused_gdn_forward(module, hidden_states, cache_params=None, attention_mask=None, **kwargs):
    """Qwen3_5GatedDeltaNet.forward (transformers 5.23.0, no-cache prefill path) with the
    transpose / conv / SiLU / transpose / split / reshape sequence replaced by one CUDA kernel."""
    import torch.nn.functional as F
    from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling

    import gdn_conv

    if cache_params is not None or module.activation != "silu" or module.conv1d.bias is not None:
        raise ValueError("fusedconv covers the no-cache prefill path with a bias-free SiLU conv only")
    hidden_states = modeling.apply_mask_to_padding_states(hidden_states, attention_mask)
    batch, length, _ = hidden_states.shape
    mixed_qkv = module.in_proj_qkv(hidden_states)
    z = module.in_proj_z(hidden_states).reshape(batch, length, -1, module.head_v_dim)
    b = module.in_proj_b(hidden_states)
    a = module.in_proj_a(hidden_states)

    query, key, value = gdn_conv.conv_silu_split(mixed_qkv, module.conv1d.weight, module.key_dim, module.value_dim)
    query = query.reshape(batch, length, -1, module.head_k_dim)
    key = key.reshape(batch, length, -1, module.head_k_dim)
    value = value.reshape(batch, length, -1, module.head_v_dim)

    beta = b.sigmoid()
    g = -module.A_log.float().exp() * F.softplus(a.float() + module.dt_bias)
    core, _ = modeling.torch_chunk_gated_delta_rule(
        query, key, value, g=g, beta=beta, initial_state=None, output_final_state=False,
        use_qk_l2norm_in_kernel=True, cu_seqlens=kwargs.pop("cu_seq_lens_q", None), **kwargs)
    core = core.reshape(-1, module.head_v_dim)
    z = z.reshape(-1, module.head_v_dim)
    core = module.norm(core, z).reshape(batch, length, -1)
    return module.out_proj(core)


def _prefix_model(lm):
    """A view of the cut model that stops before its last decoder layer.

    A shallow copy shares every parameter and submodule with `lm`; only the copied
    config differs, and Qwen3_5TextModel.forward loops over
    `self.layers[: self.config.num_hidden_layers]`.
    """
    layer_types = lm.config.layer_types
    if layer_types[-1] != "full_attention":
        raise ValueError("lastlayer needs a full-attention last layer")
    prefix = copy.copy(lm)
    prefix.config = copy.copy(lm.config)
    prefix.config.num_hidden_layers = len(lm.layers) - 1
    return prefix


def _rotary(states, cos, sin, rotate_half):
    """Transformers' apply_rotary_pos_emb for one tensor (partial rotary dims first)."""
    import torch

    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    rotary_dim = cos.shape[-1]
    rotated, passed = states[..., :rotary_dim], states[..., rotary_dim:]
    rotated = (rotated * cos) + (rotate_half(rotated) * sin)
    return torch.cat([rotated, passed], dim=-1)


def _last_token_layer(lm, hidden, rows, last):
    """The last decoder layer, evaluated only where the feature is read.

    Mirrors Qwen3_5DecoderLayer and Qwen3_5Attention (transformers 5.23.0) with
    queries restricted to one position per sequence.
    """
    import torch
    from transformers.models.qwen3_5.modeling_qwen3_5 import rotate_half

    layer = lm.layers[-1]
    attention = layer.self_attn
    batch, width, _ = hidden.shape
    head_dim = attention.head_dim

    position_ids = torch.arange(width, device=hidden.device).view(1, 1, -1).expand(3, batch, -1)
    cos, sin = lm.rotary_emb(hidden, position_ids)

    normed = layer.input_layernorm(hidden)
    keys = attention.k_norm(attention.k_proj(normed).view(batch, width, -1, head_dim)).transpose(1, 2)
    values = attention.v_proj(normed).view(batch, width, -1, head_dim).transpose(1, 2)
    keys = _rotary(keys, cos, sin, rotate_half)

    normed_last = normed[rows, last].unsqueeze(1)
    query, gate = torch.chunk(attention.q_proj(normed_last).view(batch, 1, -1, head_dim * 2), 2, dim=-1)
    gate = gate.reshape(batch, 1, -1)
    query = attention.q_norm(query.reshape(batch, 1, -1, head_dim)).transpose(1, 2)
    query = _rotary(query, cos[rows, last].unsqueeze(1), sin[rows, last].unsqueeze(1), rotate_half)

    visible = torch.arange(width, device=hidden.device).view(1, 1, 1, -1) <= last.view(-1, 1, 1, 1)
    kv_heads = keys.shape[1]
    grouped = query.reshape(batch, kv_heads, -1, head_dim)  # query head h uses KV head h // group
    attended = torch.nn.functional.scaled_dot_product_attention(
        grouped, keys, values, attn_mask=visible, scale=attention.scaling)
    attended = attended.reshape(batch, -1, 1, head_dim).transpose(1, 2).reshape(batch, 1, -1)
    attended = attention.o_proj(attended * torch.sigmoid(gate))

    residual = hidden[rows, last].unsqueeze(1) + attended
    output = residual + layer.mlp(layer.post_attention_layernorm(residual))
    return output.squeeze(1)
