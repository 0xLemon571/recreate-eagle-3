# Read-only extraction of every representation stage of the frozen target (Qwen3-1.7B) and of the EAGLE-3 fusion
# features, from ONE forward pass through the project's own TargetLLM.forward. Nothing here changes weights,
# modules or configs: hooks only copy tensors, and every hook is removed after the pass.
#
# Stage names (1-based decoder block numbers, as in the report):
#   emb          token embedding lookup output (model.model.embed_tokens)
#   in_B1        hidden_states argument entering decoder block 1 (forward pre-hook). Qwen3 adds no positional
#                vector to the residual stream (RoPE rotates q/k inside attention), so this equals `emb`; verified.
#   in_B1_ln     block 1's input_layernorm(in_B1): what block 1's attention actually reads (internal to block 1)
#   B1 .. B28    output of complete decoder block b (after both residual adds), forward hook on layers[b-1]
#   final_norm   model.model.norm(B28): the representation the LM head multiplies
#   concat       torch.cat of the EAGLE-3 feature layers (exactly as src/models/feature_fusion.py), 3*2048
#   g            FeatureFusion fc(concat) with the trained 18K epoch_4 weights, 2048
#   g_hnorm      draft midlayer.hidden_norm(g): the hidden half of the draft layer's [emb ; hidden] input

import torch

from src.models.draft_model import RMSNorm
from src.models.feature_fusion import FeatureFusion


def block_name(b: int) -> str:
    return f"B{b}"


class StageExtractor:
    def __init__(self, target, fusion_ckpt: str | None):
        self.target = target
        self.model = target.model.model                     # Qwen3Model
        self.n_layers = target.model.config.num_hidden_layers
        self.layer_ids = list(target.layer_ids)              # 0-based layer indices whose outputs EAGLE-3 fuses
        self.fusion, self.hnorm = None, None
        if fusion_ckpt:
            sd = torch.load(fusion_ckpt, map_location="cpu", weights_only=False)
            dev = target.lm_head.weight.device
            self.fusion = FeatureFusion(target.hidden_size, len(self.layer_ids)).to(dev)
            self.fusion.load_state_dict(sd["fusion"])
            self.fusion.requires_grad_(False).eval()
            cfg = target.model.config
            self.hnorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps).to(dev)
            self.hnorm.weight.data.copy_(sd["draft"]["midlayer.hidden_norm.weight"])
            self.hnorm.requires_grad_(False)

    def stage_names(self) -> list[str]:
        names = ["emb", "in_B1", "in_B1_ln"] + [block_name(b) for b in range(1, self.n_layers + 1)] + ["final_norm"]
        names += ["concat"]
        if self.fusion is not None:
            names += ["g", "g_hnorm"]
        return names

    def eagle_blocks(self) -> list[int]:
        """1-based block numbers of the fused features."""
        return [i + 1 for i in self.layer_ids]

    @torch.no_grad()
    def __call__(self, input_ids: torch.Tensor, verify: bool = False) -> dict[str, torch.Tensor]:
        """input_ids (1, T) on the target device -> {stage: (T, d)} tensors on the same device (model dtype,
        except g / g_hnorm which are fp32 like the draft's fusion). With verify=True every hook capture is
        checked against an independent path and the checks are returned under key '_checks'."""
        cap: dict[str, torch.Tensor] = {}
        hooks = []

        def out_hook(name):
            def f(module, args, output):
                cap[name] = (output[0] if isinstance(output, tuple) else output).detach()
            return f

        def pre_hook(module, args, kwargs):
            x = args[0] if args else kwargs["hidden_states"]
            cap["in_B1"] = x.detach()

        hooks.append(self.model.embed_tokens.register_forward_hook(out_hook("emb")))
        hooks.append(self.model.layers[0].register_forward_pre_hook(pre_hook, with_kwargs=True))
        hooks.append(self.model.layers[0].input_layernorm.register_forward_hook(out_hook("in_B1_ln")))
        for i in range(self.n_layers):
            hooks.append(self.model.layers[i].register_forward_hook(out_hook(block_name(i + 1))))
        hooks.append(self.model.norm.register_forward_hook(out_hook("final_norm")))
        try:
            out = self.target(input_ids)                     # project's TargetLLM.forward (output_hidden_states=True)
        finally:
            for h in hooks:
                h.remove()

        feats = out.hidden_states                            # the exact list the draft's FeatureFusion receives
        res = {k: v[0] for k, v in cap.items()}
        concat = torch.cat(feats, dim=-1)                    # same op as FeatureFusion.forward
        res["concat"] = concat[0]
        if self.fusion is not None:
            g = self.fusion(feats)
            res["g"] = g[0]
            res["g_hnorm"] = self.hnorm(g)[0]

        if verify:
            res["_checks"] = self._verify(input_ids, res, feats)
        return {k: res[k] for k in self.stage_names()} | ({"_checks": res["_checks"]} if verify else {})

    @torch.no_grad()
    def _verify(self, input_ids, res, feats) -> list[tuple[str, bool, float]]:
        """Independent checks; each entry (description, passed, max |difference|)."""
        checks = []

        def eq(desc, a, b):
            d = (a.float() - b.float()).abs().max().item()
            checks.append((desc, d == 0.0, d))

        hf = self.target.model(input_ids=input_ids, output_hidden_states=True).hidden_states
        eq("emb == embed_tokens(input_ids) (direct lookup)", res["emb"], self.target.embed_tokens(input_ids)[0])
        eq("in_B1 == emb (no additive positional embedding in Qwen3)", res["in_B1"], res["emb"])
        eq("HF hidden_states[0] == emb", hf[0][0], res["emb"])
        for b in range(1, self.n_layers):
            eq(f"HF hidden_states[{b}] == hook output of block {b}", hf[b][0], res[block_name(b)])
        eq(f"HF hidden_states[{self.n_layers}] == final_norm(B{self.n_layers})", hf[self.n_layers][0], res["final_norm"])
        eq(f"final_norm == model.norm(B{self.n_layers}) recomputed", self.model.norm(res[block_name(self.n_layers)]),
           res["final_norm"])
        # block-output hook == manual recomputation of block 1 from its input (residual adds included)
        T = input_ids.shape[1]
        pos = torch.arange(T, device=input_ids.device)[None]
        pe = self.model.rotary_emb(res["in_B1"][None], pos)
        from transformers.masking_utils import create_causal_mask
        mask = create_causal_mask(config=self.target.model.config, inputs_embeds=res["in_B1"][None],
                                  attention_mask=None, past_key_values=None, position_ids=pos)
        b1 = self.model.layers[0](res["in_B1"][None], attention_mask=mask, position_embeddings=pe, position_ids=pos)
        b1 = b1[0] if isinstance(b1, tuple) else b1
        eq("block 1 recomputed from in_B1 == hook output B1", b1[0], res["B1"])
        for j, i in enumerate(self.layer_ids):
            eq(f"EAGLE-3 feature {j} (layer_id {i}) == hook output of block {i + 1}", feats[j][0], res[block_name(i + 1)])
        lm = self.target.model.lm_head(res["final_norm"][None])
        eq("lm_head(final_norm) == model logits", lm, self.target.model(input_ids=input_ids).logits)
        return checks
