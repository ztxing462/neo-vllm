import torch
from torch import nn


class Sampler(nn.Module):

    def __init__(self):
        super().__init__()

    def compute_temperature_scaled_probs(self, logits: torch.Tensor, temperatures: torch.Tensor):
        logits = logits.to(torch.float)
        safe_temperatures = torch.where(temperatures == 0, torch.ones_like(temperatures), temperatures)
        logits.div_(safe_temperatures.unsqueeze(dim=1))
        probs = torch.softmax(logits, dim=-1, dtype=torch.float)
        return probs

    def sample_from_probs(
        self,
        probs: torch.Tensor,
        temperatures: torch.Tensor | None = None,
    ) -> torch.Tensor:
        probs = probs.to(torch.float)
        if temperatures is None:
            return torch.multinomial(probs, num_samples=1).squeeze(1)
        greedy_tokens = probs.argmax(dim=-1)
        stochastic_mask = temperatures != 0
        if not bool(torch.any(stochastic_mask)):
            return greedy_tokens
        sample_tokens = greedy_tokens.clone()
        sample_tokens[stochastic_mask] = torch.multinomial(
            probs[stochastic_mask],
            num_samples=1,
        ).squeeze(1)
        return sample_tokens

    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor, return_probs: bool = False):
        logits = logits.to(torch.float)
        greedy_tokens = logits.argmax(dim=-1)
        safe_temperatures = torch.where(temperatures == 0, torch.ones_like(temperatures), temperatures)
        logits.div_(safe_temperatures.unsqueeze(dim=1))
        probs = torch.softmax(logits, dim=-1, dtype=torch.float)

        sample_tokens = self.sample_from_probs(probs, temperatures)
        if return_probs:
            return torch.where(temperatures == 0, greedy_tokens, sample_tokens), probs
        return torch.where(temperatures == 0, greedy_tokens, sample_tokens)
