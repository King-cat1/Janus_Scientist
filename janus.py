"""Single-task Janus model, training loop, and paper-level evaluation."""
from collections.abc import Iterable

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import Tensor, nn
from torch.nn import functional as F

Batch = tuple[Tensor, Tensor, Tensor]


class Janus(nn.Module):
    """Predict the next research field from prepared event embeddings."""

    def __init__(self, fields: int = 292):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=96, nhead=12, dim_feedforward=384, dropout=0.1,
            batch_first=True, activation="gelu",
        )
        self.transformer_encoder = nn.TransformerEncoder(layer, num_layers=9)
        self.field_head = nn.Linear(96, fields + 1)

    def forward(self, embeddings: Tensor, padding_mask: Tensor) -> Tensor:
        length = embeddings.size(1)
        causal_mask = torch.ones(length, length, dtype=torch.bool, device=embeddings.device).triu(1)
        states = self.transformer_encoder(
            embeddings, mask=causal_mask, src_key_padding_mask=padding_mask,
        )
        return self.field_head(states)


def validation_ce(model: Janus, batches: Iterable[Batch]) -> float:
    """Compute CE over nonzero target fields in prepared validation batches."""
    device = next(model.parameters()).device
    model.eval()
    loss_sum, count = 0.0, 0
    with torch.inference_mode():
        for embeddings, padding, targets in batches:
            targets = targets.to(device)
            valid = targets.ne(0)
            if valid.any():
                with torch.autocast(device.type, enabled=device.type == "cuda"):
                    logits = model(embeddings.to(device), padding.to(device))
                    loss_sum += F.cross_entropy(logits[valid], targets[valid], reduction="sum").item()
                count += valid.sum().item()
    if count == 0:
        raise ValueError("Validation batches contain no field targets.")
    return loss_sum / count


def train(model: Janus, training: Iterable[Batch], validation: Iterable[Batch],
          epochs: int = 10, learning_rate: float = 3.74e-4) -> list[float]:
    """Train on reusable batch iterables and restore the best validation weights."""
    if epochs < 1:
        raise ValueError("epochs must be positive.")
    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    history = []
    best_weights = None
    best_ce = float("inf")

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        pending = 0
        steps = 0
        for embeddings, padding, targets in training:
            targets = targets.to(device)
            valid = targets.ne(0)
            if not valid.any():
                continue
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(embeddings.to(device), padding.to(device))
                loss = F.cross_entropy(logits[valid], targets[valid])
            scaler.scale(loss / 2).backward()
            pending += 1
            if pending == 2:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                pending = 0
                steps += 1
        if pending:
            scaler.unscale_(optimizer)
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(2)
            scaler.step(optimizer)
            scaler.update()
            steps += 1
        if steps == 0:
            raise ValueError("Training batches contain no field targets.")
        ce = validation_ce(model, validation)
        history.append(ce)
        if ce < best_ce:
            best_ce = ce
            best_weights = {key: value.detach().cpu().clone()
                            for key, value in model.state_dict().items()}
    if best_weights is None:
        raise RuntimeError("Training did not produce finite validation CE.")
    model.load_state_dict(best_weights)
    return history


@torch.inference_mode()
def evaluate(model: Janus, papers: Iterable[Batch]) -> dict[str, float | int | None]:
    """Score one prepared history and one multi-label target per author-paper."""
    device = next(model.parameters()).device
    model.eval()
    predictions, observations = [], []
    for embeddings, padding, labels in papers:
        padding = padding.to(device)
        lengths = (~padding).sum(dim=1)
        if (lengths == 0).any():
            raise ValueError("Each paper needs a nonempty history.")
        logits = model(embeddings.to(device), padding)
        rows = torch.arange(logits.size(0), device=device)
        scores = logits[rows, lengths - 1].float().softmax(dim=-1)[:, 1:]
        predictions.append((scores / scores.sum(dim=1, keepdim=True)).cpu().numpy())
        observations.append(labels.to(dtype=torch.bool, device="cpu").numpy())
    if not predictions:
        raise ValueError("No papers to evaluate.")
    probs, labels = np.concatenate(predictions), np.concatenate(observations)
    if labels.shape != probs.shape or not labels.any(axis=1).all():
        raise ValueError("Each paper needs a binary target vector over the research fields.")
    if probs.shape[1] < 5 or not np.isfinite(probs).all():
        raise ValueError("Evaluation requires finite scores for at least five fields.")

    ce = ((-np.log(np.maximum(probs, 1e-30)) * labels).sum(axis=1)
          / labels.sum(axis=1)).mean()
    maximum = probs.max(axis=1, keepdims=True)
    tied = probs == maximum
    hit1 = ((tied & labels).sum(axis=1) / tied.sum(axis=1)).mean()
    threshold = np.partition(probs, -5, axis=1)[:, -5, None]
    above, tied = probs > threshold, probs == threshold
    slots = 5 - above.sum(axis=1)
    total, good = tied.sum(axis=1), (tied & labels).sum(axis=1)
    miss = (~(above & labels).any(axis=1)).astype(float)
    for draw in range(5):
        active = (slots > draw) & (miss > 0)
        miss[active] *= np.maximum(0, total[active] - good[active] - draw) / (total[active] - draw)
    support = labels.sum(axis=0)
    valid = np.flatnonzero((support > 0) & (support < len(labels)))
    aucs = [roc_auc_score(labels[:, k], probs[:, k]) for k in valid]
    return {
        "author_papers": len(labels), "auc_fields": len(valid), "ce": float(ce),
        "hit1": float(hit1), "hit5": float(1 - miss.mean()),
        "macro_auc": float(np.mean(aucs)) if aucs else None,
    }
