# EAGLE training loss: L = L_cls

import torch
import torch.nn.functional as F


def token_loss(
    draft_logits: torch.Tensor,
    target_logits: torch.Tensor,
    mask: torch.Tensor | None = None,
    shift: int = 1,
) -> torch.Tensor:
    """Soft cross-entropy between the target and draft next-token distributions.

    draft_logits, target_logits: (B, T, vocab). The draft at position t is scored against the
    target's distribution at position t + shift (shift = 1 for the first draft step: the draft
    at "can" in "How can I do" predicts "do", which is the target's prediction at "I").
    mask: (B, T) bool, True for real (non-padding) tokens; positions whose target position is
    padding are ignored. Returns the mean over valid positions.
    """
    T = draft_logits.shape[1]
    p = F.softmax(target_logits[:, shift:].detach().float(), dim=-1)
    log_q = F.log_softmax(draft_logits[:, : T - shift].float(), dim=-1)
    ce = -(p * log_q).sum(-1)  # (B, T - shift)
    if mask is None:
        return ce.mean()
    m = mask[:, shift:].to(ce.dtype)
    return (ce * m).sum() / m.sum().clamp(min=1)
