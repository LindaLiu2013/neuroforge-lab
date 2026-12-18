"""Shared causal per-hand model. Each stream owns a separate state."""

import torch
from torch import nn


class ActionGRU(nn.Module):
    def __init__(self, features, classes):
        super().__init__()
        self.gru = nn.GRU(
            features, 64, num_layers=2, batch_first=True, bidirectional=False
        )
        self.head = nn.Linear(64, classes)

    def forward(self, x, state=None):
        output, state = self.gru(x, state)
        return self.head(output), state


class StreamPredictor:
    def __init__(self, model, max_gap_ns, threshold=0.0):
        self.model = model.eval()
        self.gap = max_gap_ns
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.key = self.last = self.state = None

    @torch.no_grad()
    def step(self, seq, hand, timestamp_ns, features, valid=True):
        if self.key != (seq, hand) or not valid:
            self.reset()
        if not valid:
            return None
        if self.last is not None:
            if timestamp_ns <= self.last:
                raise ValueError("clock order")
            if timestamp_ns - self.last > self.gap:
                self.reset()
        logits, self.state = self.model(features.reshape(1, 1, -1), self.state)
        self.key, self.last = (seq, hand), timestamp_ns
        prob = logits[0, 0].softmax(-1)
        return {
            "sequence_id": seq,
            "hand": hand,
            "timestamp_ns": timestamp_ns,
            "probabilities": prob.tolist(),
            "confidence": prob.max().item(),
            "prediction": prob.argmax().item() if prob.max() >= self.threshold else -1,
        }
