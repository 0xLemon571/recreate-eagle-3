# Text generation (inference): static draft tree -> tree-masked target verification -> acceptance -> append

import argparse

import torch
import yaml
from transformers import DynamicCache

from src.data.sharegpt import SYSTEM
from src.models.draft_model import DraftModel
from src.models.feature_fusion import FeatureFusion
from src.models.target_model import TargetLLM, compact_cache


class StaticTree:
    """Full `k`-ary tree of `depth` levels in breadth-first order. Node j (0-based, root excluded)
    has its children at child0[j] .. child0[j] + k - 1. The root is the pending token and is index -1."""

    def __init__(self, k: int, depth: int):
        self.k, self.depth = k, depth
        sizes = [k**d for d in range(1, depth + 1)]
        self.levels = [(sum(sizes[:d]), sum(sizes[: d + 1])) for d in range(depth)]  # node range per level
        self.n = sum(sizes)
        self.n_fed = self.levels[-1][0]            # nodes that are fed to the draft (all but the last level)
        self.child0 = [self.levels[d + 1][0] + (j - self.levels[d][0]) * k
                       for d in range(depth - 1) for j in range(*self.levels[d])]
        parent = [-1] * k + [j for j in range(self.n_fed) for _ in range(k)]
        self.depths = torch.tensor([d + 1 for d, (lo, hi) in enumerate(self.levels) for _ in range(lo, hi)])
        anc = torch.zeros(self.n, self.n, dtype=torch.bool)  # anc[i, j]: node i attends node j (ancestor or self)
        for i in range(self.n):
            anc[i, i] = True
            if parent[i] >= 0:
                anc[i] |= anc[parent[i]]
        self.anc = anc

    def children(self, node: int) -> range:
        c0 = 0 if node < 0 else self.child0[node]
        return range(c0, c0 + self.k)

    def verify_mask(self, past: int, device) -> torch.Tensor:
        """Target mask over [root, nodes] with `past` cached tokens: (1, 1, n+1, past+n+1)."""
        m = torch.zeros(self.n + 1, self.n + 1, dtype=torch.bool)
        m[:, 0] = True                              # everyone sees the root
        m[1:, 1:] = self.anc
        return torch.cat([torch.ones(self.n + 1, past, dtype=torch.bool), m], 1)[None, None].to(device)


def probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Target/draft distribution; temperature 0 gives a one-hot on the argmax (greedy)."""
    if temperature == 0:
        return torch.nn.functional.one_hot(logits.argmax(-1), logits.shape[-1]).float()
    return torch.softmax(logits.float() / temperature, dim=-1)


def draft_tree(draft, tree, g_last, y, cache, temperature):
    """Expand the tree with the draft model. Returns the node tokens (n,) and the draft
    distributions q (n_fed + 1, V): row 0 is the root's, row j + 1 is node j's."""
    a, logits = draft(g_last, y.view(1, 1), past_key_values=cache)          # root: [g ; emb(y)]
    base = cache.get_seq_length()
    feat, lg = a[0], logits[0]                                              # (parents, H), (parents, V)
    q, tokens = [probs(lg, temperature)], []
    for d, (lo, hi) in enumerate(tree.levels):
        tok = lg.topk(tree.k, dim=-1).indices.reshape(-1)                   # parent-major, descending prob
        tokens.append(tok)
        if d == tree.depth - 1:
            break
        feat = feat.repeat_interleave(tree.k, 0)                            # parent's `a` replaces `g`
        mask = torch.cat([torch.ones(hi - lo, base, dtype=torch.bool), tree.anc[lo:hi, :hi]], 1)
        pos = torch.full((1, hi - lo), base - 1 + d + 1, device=tok.device)
        a, logits = draft(feat[None], tok[None], position_ids=pos,
                          attention_mask=mask[None, None].to(tok.device), past_key_values=cache)
        feat, lg = a[0], logits[0]
        q.append(probs(lg, temperature))
    return torch.cat(tokens), torch.cat(q)


def accept(tree, tokens, q, logits, temperature):
    """Speculative-sampling acceptance (Leviathan et al. 2023) walked down the tree: at each node
    try its children in rank order, accept child x with prob min(1, p(x)/q(x)); after a rejection
    p <- norm(max(0, p - q)). If all children are rejected, or a leaf is reached, the extra token
    is sampled from the current p. Returns (accepted node indices, extra token)."""
    node, accepted = -1, []
    while True:
        p0 = p = probs(logits[node + 1], temperature)
        if node >= tree.n_fed:                                              # leaf: bonus token
            return accepted, torch.multinomial(p, 1)[0]
        qn = q[node + 1]
        for c in tree.children(node):
            x = tokens[c]
            if torch.rand((), device=p.device) < torch.clamp(p[x] / qn[x], max=1.0):
                accepted.append(c)
                node = c
                break
            r = (p - qn).clamp_min(0)
            p = r / r.sum() if r.sum() > 0 else p0   # r.sum() == 0 only if p == q, where rejection cannot occur
        else:
            return accepted, torch.multinomial(p, 1)[0]


@torch.no_grad()
def generate(target, fusion, draft, input_ids, cfg):
    """input_ids: (1, n). Returns (new token ids, accepted-token count per round + 1)."""
    tree, temp = StaticTree(cfg["top_k"], cfg["depth"]), cfg["temperature"]
    temp_q = temp if temp > 0 else 1.0                                      # q for greedy only needs a valid distribution
    device = input_ids.device

    out = target(input_ids, use_cache=True)
    t_cache, g = out.past_key_values, fusion(out.hidden_states)
    d_cache = DynamicCache()
    if input_ids.shape[1] > 1:
        draft(g[:, :-1], input_ids[:, 1:], past_key_values=d_cache)         # draft entries [g_t ; emb(x_{t+1})]
    y = torch.multinomial(probs(out.logits[0, -1], temp), 1)[0]             # pending token, not yet in the target cache
    new, lengths, g_last = [y], [], g[:, -1:]
    eos = target.tokenizer.eos_token_id

    while len(new) < cfg["max_new_tokens"] and new[-1].item() != eos:
        L = t_cache.get_seq_length()
        tokens, q = draft_tree(draft, tree, g_last, y, d_cache, temp_q)

        ids = torch.cat([y.view(1), tokens])[None]
        pos = (L + torch.cat([torch.zeros(1, dtype=torch.long), tree.depths]))[None].to(device)
        o = target(ids, attention_mask=tree.verify_mask(L, device), position_ids=pos,
                   past_key_values=t_cache, use_cache=True)
        accepted, y = accept(tree, tokens, q, o.logits[0], temp)

        path = torch.tensor([0] + [c + 1 for c in accepted], device=device)  # root + accepted nodes
        gv = fusion([h[:, path] for h in o.hidden_states])                  # true target features on the path
        compact_cache(t_cache, L, path)
        if tree.n_fed:
            d_cache.crop(-tree.n_fed)                                       # drop the tree entries (built from draft `a`)
        if accepted:                                                        # re-add the accepted path with true features
            draft(gv[:, :-1], tokens[accepted][None], past_key_values=d_cache)
        new += [tokens[c] for c in accepted] + [y]
        lengths.append(len(accepted) + 1)
        g_last = gv[:, -1:]

    new = torch.stack(new)[: cfg["max_new_tokens"]]
    stop = (new == eos).nonzero()
    return (new[: stop[0, 0] + 1] if len(stop) else new), lengths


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
    device = target.lm_head.weight.device
    fusion = FeatureFusion(target.hidden_size, len(target.layer_ids)).to(device)
    draft = DraftModel(target)
    ckpt = torch.load(icfg["checkpoint"], map_location=device)
    fusion.load_state_dict(ckpt["fusion"])
    draft.load_state_dict(ckpt["draft"])

    text = f"{SYSTEM} USER: {args.prompt} ASSISTANT:"
    ids = target.tokenizer(text, return_tensors="pt").input_ids.to(device)
    new, lengths = generate(target, fusion, draft, ids, icfg)
    print(target.tokenizer.decode(new, skip_special_tokens=True))
    print(f"\n{len(new)} tokens, mean accepted per round {sum(lengths) / max(len(lengths), 1):.2f}")


if __name__ == "__main__":
    main()
