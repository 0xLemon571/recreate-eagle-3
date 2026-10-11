# take the features form the feature_fusion.py and concativate it with the shifted embedding vectors and then pass it through the draft model

import torch
import torch.nn as nn
from transformers import Cache
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding

from src.models.target_model import TargetLLM


class DraftModel(nn.Module):
    """[g or a ; emb(shifted token)] -> FC -> decoder layer (causal) -> a -> norm -> target LM head."""

    def __init__(self, target: TargetLLM):
        super().__init__()
        cfg, H = target.model.config, target.hidden_size
        device = target.lm_head.weight.device
        # shared frozen target modules, kept in a tuple so they are not registered
        # here (keeps them out of draft.parameters() and the draft checkpoint)
        self._shared = (target.embed_tokens, target.model.model.norm, target.lm_head)

        self.fc = nn.Linear(2 * H, H, bias=False, dtype=torch.float32, device=device)
        self.decoder = LlamaDecoderLayer(cfg, layer_idx=0).float().to(device)
        self.rotary = LlamaRotaryEmbedding(cfg).to(device)

    def forward(
        self,
        feature: torch.Tensor,
        tokens: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """feature: g (first step) or the previous a, (B, T, H); tokens: shifted token ids, (B, T).
        attention_mask: optional 4D mask (B, 1, T, past + T); None gives plain causal attention.
            For a draft tree pass the tree mask and the tree depths as position_ids.
        past_key_values: optional KV cache (e.g. DynamicCache), updated in place; the caller
            owns it and calls compact_cache (target_model.py) to keep only the accepted path.
        Returns (a, logits), a: (B, T, H) float32, logits: (B, T, vocab) float32."""
        embed, norm, lm_head = self._shared
        past = past_key_values.get_seq_length() if past_key_values is not None else 0
        if position_ids is None:
            position_ids = torch.arange(past, past + tokens.shape[1], device=tokens.device)[None]

        with torch.no_grad():
            emb = embed(tokens)
        if attention_mask is None and past_key_values is not None:
            # with a cache the default is_causal mask would align to the wrong corner
            T = tokens.shape[1]
            mask = torch.ones(T, T, dtype=torch.bool, device=tokens.device).tril()
            attention_mask = torch.cat([mask.new_ones(T, past), mask], dim=1)[None, None]
        x = self.fc(torch.cat([feature, emb.to(feature.dtype)], dim=-1))
        a = self.decoder(
            x,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=past_key_values is not None,
            position_embeddings=self.rotary(x, position_ids),
        )
        logits = lm_head(norm(a).to(lm_head.weight.dtype))  # grads flow to `a`, head weights stay frozen
        return a, logits.float()
