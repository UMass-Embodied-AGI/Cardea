import numpy as np
import torch
from einops import rearrange
from torch.types import _size
from torch import nn
from typing import Optional


class LinearNormalizer(nn.Module):
    def __init__(self, stats: dict[str, np.ndarray], type: str = 'bounds99'):
        super().__init__()

        self._repr = ""
        match type:
            case 'normal':
                scale = (stats['max'] - stats['min']) / 2.
                offset = (stats['max'] + stats['min']) / 2.
                self.register_buffer('scale', torch.as_tensor(scale).detach())
                self.register_buffer('offset', torch.as_tensor(offset).detach())
                self._repr = f"Type: {type}\n{self.scale=}\n{self.offset=}"

            case 'bounds':
                min = stats['min']
                max = stats['max']
                self.register_buffer('min', torch.as_tensor(min).detach())
                self.register_buffer('max', torch.as_tensor(max).detach())
                self._repr = f"Type: {type}\n{self.min=}\n{self.max=}"

            case 'bounds99':
                min = stats['q01']
                max = stats['q99']
                self.register_buffer('min', torch.as_tensor(min).detach())
                self.register_buffer('max', torch.as_tensor(max).detach())
                self._repr = f"Type: {type}\n{self.min=}\n{self.max=}"

            case _:
                raise RuntimeError(f'Invalid {type=}')

        self._type = type
        self.register_buffer('_normalize_mask', torch.as_tensor([1, 1, 1, 1, 1, 1, 0]).long().detach())

    def __repr__(self) -> str:
        return self._repr

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype

        match self._type:
            case 'normal':
                xn = (x.float() - self.offset) / self.scale

            case 'bounds' | 'bounds99':
                xn = 2 * (x - self.min) / (self.max - self.min + 1e-8) - 1

            case _:
                raise RuntimeError(f'Invalid {type=}')

        mask = rearrange(self._normalize_mask, 'd -> ' + '1 ' * (x.ndim - 1) + 'd')
        xn = xn * mask + x

        return torch.clip(xn, min=-1, max=1).to(dtype)


def bernoulli_tensor(
    size: _size,
    p: float,
    device: Optional[torch.device] = None,
    generator: Optional[torch.Generator] = None,
):
    return torch.bernoulli(torch.full(size, p, device=device), generator=generator)
