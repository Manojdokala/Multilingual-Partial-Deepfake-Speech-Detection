"""Extra supervision for annotated partial clips; unknown frames never contribute."""
import torch
import torch.nn.functional as F

BALANCED_BCE_WEIGHT = 0.75
DICE_WEIGHT = 0.40

def partial_localization_loss(frame, batch):
    logits = frame.float()
    targets = batch["targets"].float()
    known = batch["valid"] & (targets >= 0)
    terms_bce, terms_dice = [], []
    for i, category in enumerate(batch["category"]):
        if category != "partial_fake" or not known[i].any():
            continue
        x, y = logits[i][known[i]], targets[i][known[i]]
        pos, neg = y == 1, y == 0
        if not (pos.any() and neg.any()):
            # No reliable positive/negative contrast: retain original task loss.
            continue
        per_frame = F.binary_cross_entropy_with_logits(x, y, reduction="none")
        terms_bce.append(0.5 * (per_frame[pos].mean() + per_frame[neg].mean()))
        p = x.sigmoid()
        terms_dice.append(1 - (2 * (p * y).sum() + 1e-6) / (p.sum() + y.sum() + 1e-6))
    zero = logits.sum() * 0.0
    if not terms_bce:
        return zero, zero, 0
    # Average over batch size rather than annotated partial count: a fixed
    # per-utterance contribution, including batches without usable partial clips.
    return (torch.stack(terms_bce).sum() / logits.shape[0],
            torch.stack(terms_dice).sum() / logits.shape[0], len(terms_bce))
