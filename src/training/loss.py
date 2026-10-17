# EAGLE-3 training loss (reference eagle/traineagle3/cnets.py): soft cross-entropy against the target
# distribution restricted to the draft vocabulary, and the per-step top-1 accuracy

import torch
import torch.nn.functional as F


def target_distribution(target_logits: torch.Tensor, t2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """target_logits: (B, T, vocab). Returns p = softmax over the draft-vocabulary columns only, (B, T, draft_vocab),
    and in_vocab: (B, T) bool, True where the target's argmax token is in the draft vocabulary."""
    in_vocab = t2d[target_logits.argmax(-1)]
    p = F.softmax(target_logits[..., t2d].float(), dim=-1)
    return p.detach(), in_vocab


def token_loss(draft_logits: torch.Tensor, p: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """-sum_v p log q, summed over the vocabulary and averaged over ALL B*T positions (masked ones count as zero),
    as in the reference. draft_logits, p: (B, T, draft_vocab); mask: (B, T) bool."""
    ce = -(p * F.log_softmax(draft_logits.float(), dim=-1)).sum(-1)
    return (ce * mask).mean()


@torch.no_grad()
def accuracy(draft_logits: torch.Tensor, p: torch.Tensor, mask: torch.Tensor, loss_mask: torch.Tensor) -> float:
    """Top-1 agreement with the target on `mask` positions, divided by the number of `loss_mask` positions
    (reference: positions whose target token is outside the draft vocabulary count as misses)."""
    hit = (draft_logits.argmax(-1) == p.argmax(-1)) & mask
    return (hit.sum() / (loss_mask.sum() + 1e-6)).item()
