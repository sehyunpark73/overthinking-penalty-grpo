from dataclasses import dataclass

from simple_parsing import parse
import torch
from torch import Tensor

from utils.hub import has_model, save_model
from utils.model import find_linears, load_model
from utils.path import make_model_hub_path

NVFP4_GROUP_SIZE = 16
MIN_SCALE = 2**-125
FP4_MAX_MAGNITUDE = 6
FP8_MAX_MAGNITUDE = 448


@dataclass
class Config:
    model_name: str = "Qwen/Qwen3.5-2B"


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


@torch.no_grad()
def main() -> None:
    config = parse(Config)
    model_hub_path = make_model_hub_path("nvfp4", config.model_name)

    if has_model(model_hub_path):
        print(f"{model_hub_path} already quantized")
        return

    model = load_model(config.model_name)
    for linear in find_linears(model):
        linear.weight.copy_(quantize_nvfp4(linear.weight))
    save_model(model, model_hub_path)


if __name__ == "__main__":
    main()
