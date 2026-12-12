import torch
from torch import Tensor
from torch.nn import Module

NVFP4_GROUP_SIZE = 16
MIN_SCALE = 2**-125
FP4_MAX_MAGNITUDE = 6
FP8_MAX_MAGNITUDE = 448


def quantize_nvfp4(
    weight: Tensor,
) -> Tensor:
    groups = weight.float().reshape(weight.shape[0], -1, NVFP4_GROUP_SIZE)
    tensor_scale = groups.abs().amax().clamp(min=MIN_SCALE) / (FP4_MAX_MAGNITUDE * FP8_MAX_MAGNITUDE)
    group_scale = (groups.abs().amax(dim=-1, keepdim=True) / FP4_MAX_MAGNITUDE / tensor_scale).to(torch.float8_e4m3fn).float()
    scale = (group_scale * tensor_scale).clamp(min=MIN_SCALE)
    magnitude = (groups.abs() / scale).clamp(max=FP4_MAX_MAGNITUDE)
    step = torch.where(magnitude < 2, 0.5, torch.where(magnitude < 4, 1.0, 2.0))
    quantized_groups = torch.sign(groups) * torch.round(magnitude / step) * step * scale
    return quantized_groups.reshape(weight.shape)


class QuantizeSTE(Module):
    def forward(
        self,
        weight: Tensor,
    ) -> Tensor:
        with torch.no_grad():
            quantized_weight = quantize_nvfp4(weight)
        return weight + (quantized_weight - weight).detach()
