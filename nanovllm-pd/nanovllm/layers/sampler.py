import torch
from torch import nn


class Sampler(nn.Module):

    def __init__(self, greedy: bool = False):
        super().__init__()
        self.greedy = bool(greedy)

    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        if self.greedy:
            return logits.argmax(dim=-1)
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))
        probs = torch.softmax(logits, dim=-1)
        sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
        return sample_tokens
