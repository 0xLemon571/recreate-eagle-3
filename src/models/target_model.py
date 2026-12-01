# load the target model with freezed weights and then pass the prefix within it to predict the next word and also run at the time of infrencing with tree masking

import os
from typing import NamedTuple, Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


class TargetOutput(NamedTuple):
    logits: torch.Tensor                  # (B, T, vocab)
    hidden_states: list[torch.Tensor]     # [low, middle, high], each (B, T, hidden)
    past_key_values: Optional[object]


@torch.no_grad()
def compact_cache(cache, prefix_len: int, accepted: torch.Tensor) -> None:
    """Keep the first `prefix_len` KV entries plus the accepted tree nodes, packed contiguously.

    `accepted`: indices of the accepted nodes within the tree block appended after the prefix,
    ordered root to leaf. Everything else in the block is dropped. Works in place on any
    DynamicCache (target or draft); the same indices are applied to every batch row, so use B = 1.
    """
    for layer in cache.layers:
        keep = torch.cat([torch.arange(prefix_len, device=layer.keys.device), prefix_len + accepted.to(layer.keys.device)])
        layer.keys = layer.keys.index_select(-2, keep)
        layer.values = layer.values.index_select(-2, keep)


class TargetLLM(nn.Module):
    """Frozen target LLM (Qwen3-1.7B, bf16). Exposes multi-layer features and its LM head."""

    def __init__(self, cfg: dict):
        super().__init__()
        cache_dir = os.path.expanduser(cfg["cache_dir"]) if cfg.get("cache_dir") else None
        self.tokenizer = AutoTokenizer.from_pretrained(cfg["name"], cache_dir=cache_dir)
        quant = cfg.get("quantization") or {}
        kwargs = {}
        if quant.get("enabled"):
            # QLoRA-style 4-bit loading of the frozen target (quantization only, no LoRA adapters);
            # needs bitsandbytes and a CUDA GPU, and fails loudly otherwise
            kwargs = dict(
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type=quant["quant_type"],
                    bnb_4bit_use_double_quant=quant["double_quant"],
                    bnb_4bit_compute_dtype=getattr(torch, quant["compute_dtype"]),
                ),
                device_map={"": cfg["device"]},  # a 4-bit model cannot be moved with .to()
            )
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg["name"], dtype=getattr(torch, cfg["dtype"]), cache_dir=cache_dir, **kwargs
        )
        if not kwargs:
            self.model.to(cfg["device"])
        self.model.requires_grad_(False) # freeze param
        self.model.eval() # put model into evaluation mode

        self.layer_ids = list(cfg["feature_layer_ids"])
        n_layers = self.model.config.num_hidden_layers # no of layers in model
        if not all(0 <= i < n_layers for i in self.layer_ids):
            raise ValueError(f"feature_layer_ids must lie in [0, {n_layers}), got {self.layer_ids}")
        # hidden_states[n_layers] is taken after the final norm, so the raw output of the last decoder layer is kept
        # by a read-only forward hook when that layer is a feature layer
        self._last_raw = None
        if n_layers - 1 in self.layer_ids:
            self.model.model.layers[n_layers - 1].register_forward_hook(self._keep_last_raw)

    def _keep_last_raw(self, module, args, output) -> None:
        self._last_raw = output[0] if isinstance(output, tuple) else output

    def train(self, mode: bool = True):
        return super().train(False)  # target stays in eval mode

    @property
    def lm_head(self) -> nn.Module:
        """Original LM head, reused by the draft model."""
        return self.model.lm_head

    @property
    def embed_tokens(self) -> nn.Module:
        """Original embedding layer, reused by the draft model for the shifted token."""
        return self.model.get_input_embeddings()

    @property
    def hidden_size(self) -> int:
        return self.model.config.hidden_size

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[object] = None,
        use_cache: bool = False,
    ) -> TargetOutput:
        """Run the prefix. For tree verification pass the tree mask as a 4D
        `attention_mask` (B, 1, T, past+T) and the tree depths as `position_ids`."""
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_hidden_states=True,
        )
        # hidden_states[0] is the embedding output, so layer i's output is at i + 1 (the last layer: raw, from the hook)
        last = self.model.config.num_hidden_layers - 1
        feats = [self._last_raw if i == last else out.hidden_states[i + 1] for i in self.layer_ids]
        self._last_raw = None
        return TargetOutput(out.logits, feats, out.past_key_values if use_cache else None)
