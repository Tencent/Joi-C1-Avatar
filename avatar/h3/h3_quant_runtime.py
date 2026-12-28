# Adapted for single-GPU avatar inference. Imports and runtime scope have changed.
import torch
from torch import nn
from .model import ADALN_MODALITIES


class DiscreteAdaLNModulation(nn.Module):
    """Exact precomputed table replacing a [96768, 2688] per-block AdaLN projection."""

    def __init__(self, table: dict[int, tuple[torch.Tensor, ...]]) -> None:
        super().__init__()
        self.keys: list[int] = sorted(table.keys())
        self.key_to_idx = {k: i for i, k in enumerate(self.keys)}
        # Store stacked [num_t, 6, 3 * hidden] in bf16 for fast indexing
        stacked = torch.stack([torch.stack(table[k], dim=0) for k in self.keys], dim=0)
        self.register_buffer("table", stacked, persistent=True)

    def forward(self, t_keys: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # t_keys: 1D int64 tensor of rounded timestep keys (scaled by 1000)
        idx = torch.tensor([self.key_to_idx[int(v)] for v in t_keys.tolist()], device=self.table.device)
        # table[idx]: [B_t, 6, 3*H] -> reshape each of 6 chunks to [B_t*3, H]
        sel = self.table.index_select(0, idx)  # [B_t, 6, 3*H]
        hidden = sel.shape[2] // ADALN_MODALITIES
        return tuple(sel[:, i, :].reshape(-1, hidden) for i in range(6))


class DiscreteAdaLNOut(nn.Module):
    def __init__(self, norm: nn.Module, shift_scale_table: dict[int, tuple[torch.Tensor, torch.Tensor]]) -> None:
        super().__init__()
        self.norm = norm
        self.keys = sorted(shift_scale_table.keys())
        self.key_to_idx = {k: i for i, k in enumerate(self.keys)}
        shifts = torch.stack([shift_scale_table[k][0] for k in self.keys], dim=0)
        scales = torch.stack([shift_scale_table[k][1] for k in self.keys], dim=0)
        self.register_buffer("shifts", shifts, persistent=True)
        self.register_buffer("scales", scales, persistent=True)

    def forward(self, hidden_states: torch.Tensor, t_keys: torch.Tensor, timestep_indices: torch.Tensor) -> torch.Tensor:
        idx = torch.tensor([self.key_to_idx[int(v)] for v in t_keys.tolist()], device=self.shifts.device)
        shift = self.shifts.index_select(0, idx)
        scale = self.scales.index_select(0, idx)
        hidden_states = self.norm(hidden_states)
        return hidden_states * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(
            0, timestep_indices
        )


def _tkey(val: float) -> int:
    return int(round(float(val) * 1_000_000.0))
