from dataclasses import dataclass

from simple_parsing import parse
import torch

from utils.hub import has_model, save_model
from utils.model import find_linears, load_model
from utils.path import make_model_hub_path
from utils.quantize import quantize_nvfp4


@dataclass
class Config:
    model_name: str = "Qwen/Qwen3.5-2B"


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
