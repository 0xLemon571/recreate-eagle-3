# collect the features from different decoder layer and then pass it through FC layer to produce a combined feature

import torch
import torch.nn as nn


class FeatureFusion(nn.Module):
    """Concatenate (low, middle, high) target hidden states and project 3*hidden -> hidden (`g`)."""

    def __init__(self, hidden_size: int, num_features: int = 3):
        super().__init__()
        self.fc = nn.Linear(num_features * hidden_size, hidden_size, bias=False, dtype=torch.float32)

    def forward(self, hidden_states: list[torch.Tensor]) -> torch.Tensor:
        """hidden_states: list of (B, T, hidden) -> g: (B, T, hidden)."""
        x = torch.cat(hidden_states, dim=-1)
        return self.fc(x.to(self.fc.weight.dtype))
