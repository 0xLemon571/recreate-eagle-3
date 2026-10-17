# Text generation (inference) with EAGLE-3: dynamic draft tree -> tree-masked target verification -> greedy
# acceptance -> append. Ported from the EAGLE-3 reference (eagle/model/cnets.py topK_genrate,
# eagle/model/utils.py tree_decoding / evaluate_posterior / update_inference_inputs, eagle/model/ea_model.py).

import argparse

import torch
import yaml

from src.data.sharegpt import chat_prompt, to_messages
from src.models.draft_model import DraftModel
from src.models.feature_fusion import FeatureFusion
from src.models.target_model import TargetLLM, compact_cache


class DraftState:
    """Draft KV cache over the accepted prefix (reference `stable_kv`). Entry j holds [g_j ; emb(x_{j+1})]."""

    def __init__(self):
        self.kv = None

    def __len__(self) -> int:
        return 0 if self.kv is None else self.kv[0].shape[2]


def prefix_mask(q_len: int, past: int, device) -> torch.Tensor:
    """Boolean (1, 1, q_len, past + q_len): all past entries plus causal attention among the new ones."""
    new = torch.ones(q_len, q_len, dtype=torch.bool, device=device).tril()
    return torch.cat([torch.ones(q_len, past, dtype=torch.bool, device=device), new], 1)[None, None]


@torch.no_grad()
def draft_tree(draft, state: DraftState, hidden, tokens, total_tokens: int, depth: int, top_k: int):
    """Reference topK_genrate. hidden: (1, m, H) fused target features of the newly accepted positions;
    tokens: (1, m) the token after each of them (the last one is the pending, not yet verified token).
    Extends the stable draft cache with these m entries, then grows a tree for `depth` levels keeping the
    `top_k` best nodes by cumulative draft log-probability per level, and keeps the `total_tokens` best nodes.
    Returns draft_tokens (1, total_tokens + 1) with the pending token first, retrieve_indices (leaves, max_depth),
    tree_mask (total_tokens + 1, total_tokens + 1) bool and tree_position_ids (total_tokens + 1,)."""
    device = hidden.device
    d2t = draft.d2t
    sample_token = tokens[:, -1]
    past = len(state)
    pos = torch.arange(past, past + tokens.shape[1], device=device)[None]
    a, state.kv = draft(hidden, tokens, pos, prefix_mask(tokens.shape[1], past, device), past=state.kv)
    len_posi = len(state)

    last_hidden = a[:, -1]
    last_p = torch.log_softmax(draft.logits(last_hidden).float(), dim=-1)
    top = torch.topk(last_p, top_k, dim=-1)
    topk_index, scores = top.indices, top.values[0]
    scores_list, parents_list = [scores[None]], [torch.zeros(1, dtype=torch.long, device=device)]
    ss_token = [topk_index + d2t[topk_index]]
    input_ids = topk_index + d2t[topk_index]
    input_hidden = last_hidden[None].repeat(1, top_k, 1)
    tree_mask_init = torch.eye(top_k, dtype=torch.bool, device=device)[None, None]
    tree_mask = tree_mask_init
    topk_cs_index = torch.arange(top_k, device=device)
    kv = state.kv
    for i in range(depth):
        mask = torch.cat([torch.ones(1, 1, top_k, len_posi, dtype=torch.bool, device=device), tree_mask], dim=3)
        position_ids = torch.full((1, top_k), len_posi + i, device=device)
        out_hidden, kv = draft(input_hidden, input_ids, position_ids, mask, past=kv)
        bias = 1 + top_k ** 2 * max(0, i - 1) + (top_k if i > 0 else 0)
        parents_list.append(topk_cs_index + bias)
        last_p = torch.log_softmax(draft.logits(out_hidden[0]).float(), dim=-1)
        top = torch.topk(last_p, top_k, dim=-1)
        topk_index, topk_p = top.indices, top.values
        cu_scores = topk_p + scores[:, None]
        topk_cs = torch.topk(cu_scores.view(-1), top_k, dim=-1)
        topk_cs_index, scores = topk_cs.indices, topk_cs.values
        out_ids = topk_cs_index // top_k
        input_hidden = out_hidden[:, out_ids]
        input_ids = topk_index.view(-1)[topk_cs_index][None]
        input_ids = input_ids + d2t[input_ids]
        ss_token.append(topk_index + d2t[topk_index])
        scores_list.append(cu_scores)
        tree_mask = torch.cat((tree_mask[:, :, out_ids], tree_mask_init), dim=3)

    scores_list = torch.cat(scores_list, dim=0).view(-1)
    ss_token_list = torch.cat(ss_token, dim=0).view(-1)
    top_scores_index = torch.sort(torch.topk(scores_list, total_tokens, dim=-1).indices).values
    draft_tokens = torch.cat((sample_token, ss_token_list[top_scores_index]), dim=0)
    draft_parents = torch.cat(parents_list, dim=0)[top_scores_index // top_k].long()
    mask_index = torch.searchsorted(top_scores_index, draft_parents - 1, right=False)
    mask_index[draft_parents == 0] = -1
    mask_index_list = (mask_index + 1).tolist()

    tree = torch.eye(total_tokens + 1, dtype=torch.bool)
    tree[:, 0] = True
    for i in range(total_tokens):
        tree[i + 1].add_(tree[mask_index_list[i]])
    tree_position_ids = tree.sum(dim=1) - 1
    max_depth = int(tree_position_ids.max()) + 1
    noleaf = set(mask_index_list)
    retrieve = []
    pos_list = tree_position_ids.tolist()
    for i in range(total_tokens + 1):
        if i not in noleaf:
            row, cid = [-1] * max_depth, i
            for j in reversed(range(pos_list[i] + 1)):
                row[j] = cid
                cid = mask_index_list[cid - 1]
            retrieve.append(row)
    return (draft_tokens[None], torch.tensor(retrieve, dtype=torch.long, device=device), tree.to(device),
            tree_position_ids.to(device))


def evaluate_posterior(logits: torch.Tensor, candidates: torch.Tensor):
    """Greedy (reference evaluate_posterior, logits_processor None): the candidate path whose tokens match the
    target argmax for the longest prefix. logits, candidates: per path, (paths, max_depth[, vocab])."""
    posterior = (candidates[:, 1:] == logits[:, :-1].argmax(-1)).int()
    lengths = torch.cumprod(posterior, dim=1).sum(dim=1)
    accept_length = int(lengths.max())
    best = int(lengths.argmax()) if accept_length else 0
    return best, accept_length, logits[best, accept_length]


@torch.no_grad()
def generate(target, fusion, draft, input_ids, cfg, stop_ids=None):
    """input_ids: (1, n). Returns (new token ids, tokens added per verification round)."""
    if cfg["temperature"] != 0:
        raise NotImplementedError("only greedy decoding (temperature 0) is implemented")
    stop_ids = set(stop_ids or [target.tokenizer.eos_token_id])
    total, depth, top_k = cfg["total_token"] - 1, cfg["depth"], cfg["top_k"]   # reference: total_tokens - 1
    n0 = input_ids.shape[1]

    out = target(input_ids, use_cache=True)
    t_cache = out.past_key_values
    token = out.logits[:, -1].argmax(-1, keepdim=True)                       # pending token, not yet in t_cache
    state = DraftState()
    hidden = fusion(out.hidden_states)                                       # g_0 .. g_{n-1}
    tokens = torch.cat([input_ids[:, 1:], token], dim=1)                     # x_1 .. x_n
    lengths = []
    while True:
        draft_tokens, retrieve, tree_mask, tree_pos = draft_tree(draft, state, hidden, tokens, total, depth, top_k)
        L = input_ids.shape[1]
        mask = torch.cat([torch.ones(len(tree_mask), L, dtype=torch.bool, device=tree_mask.device), tree_mask], 1)[None, None]
        o = target(draft_tokens, attention_mask=mask, position_ids=(tree_pos + L)[None], past_key_values=t_cache,
                   use_cache=True)
        padded = torch.cat([draft_tokens, draft_tokens.new_full((1, 1), -1)], dim=1)
        candidates = padded[0, retrieve]
        best, acc, next_logits = evaluate_posterior(o.logits[0, retrieve], candidates)
        select = retrieve[best, : acc + 1]
        input_ids = torch.cat([input_ids, candidates[None, best, : acc + 1]], dim=1)
        compact_cache(t_cache, L, select)
        hidden = fusion([h[:, select] for h in o.hidden_states])
        token = next_logits.argmax(-1).view(1, 1)
        tokens = torch.cat([input_ids[:, L + 1:], token], dim=1)
        lengths.append(acc + 1)
        new = input_ids[0, n0:]
        if stop_ids & set(new.tolist()) or len(new) > cfg["max_new_tokens"]:
            break
    new = new[: cfg["max_new_tokens"]]
    stop = [i for i, t in enumerate(new.tolist()) if t in stop_ids]
    return (new[: stop[0] + 1] if stop else new), lengths


def load_draft(target: TargetLLM, draft_vocab_size: int, checkpoint: str):
    """FeatureFusion + DraftModel from a train.py checkpoint, or from a public EAGLE-3 draft (`hf:<repo>`,
    reference key layout: fc.*, midlayer.*, norm.*, lm_head.*, d2t, t2d). Cast to the target dtype for inference."""
    device = target.lm_head.weight.device
    fusion = FeatureFusion(target.hidden_size, len(target.layer_ids)).to(device)
    draft = DraftModel(target, draft_vocab_size)
    if checkpoint.startswith("hf:"):
        from huggingface_hub import hf_hub_download
        sd = torch.load(hf_hub_download(checkpoint[3:], "pytorch_model.bin"), map_location=device)
        fusion.load_state_dict({"fc.weight": sd.pop("fc.weight")})
        draft.load_state_dict({k: v for k, v in sd.items() if not k.startswith("embed_tokens")})
    else:
        ckpt = torch.load(checkpoint, map_location=device)
        fusion.load_state_dict(ckpt["fusion"])
        draft.load_state_dict(ckpt["draft"])
    dtype = target.lm_head.weight.dtype
    return fusion.to(dtype).eval(), draft.to(dtype).eval()


def stop_token_ids(target: TargetLLM) -> list[int]:
    ids = target.model.generation_config.eos_token_id
    return sorted({target.tokenizer.eos_token_id} | set(ids if isinstance(ids, list) else [ids]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--prompt", required=True)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    icfg = {**cfg["inference"], "depth": cfg["draft"]["depth"]}
    missing = [k for k in ("temperature", "max_new_tokens", "seed", "checkpoint") if icfg.get(k) is None]
    if missing:
        raise ValueError(f"config `inference` has no value for: {missing}")
    torch.manual_seed(icfg["seed"])

    target = TargetLLM(cfg["target_model"])
    fusion, draft = load_draft(target, cfg["draft"]["draft_vocab_size"], icfg["checkpoint"])
    chat = cfg["chat"]
    text = chat_prompt(target.tokenizer, to_messages([{"from": "human", "value": args.prompt}], chat["system"]),
                       chat["enable_thinking"])
    ids = target.tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(target.lm_head.weight.device)
    new, lengths = generate(target, fusion, draft, ids, icfg, stop_token_ids(target))
    print(target.tokenizer.decode(new, skip_special_tokens=True))
    print(f"\n{len(new)} tokens, mean accepted per round {sum(lengths) / max(len(lengths), 1):.2f}")


if __name__ == "__main__":
    main()
