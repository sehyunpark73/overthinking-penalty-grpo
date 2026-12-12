import torch
from torch.nn import Linear
from transformers import AutoModelForImageTextToText, PreTrainedModel


def load_model(
    model_path: str,
    dtype: torch.dtype = torch.bfloat16,
) -> PreTrainedModel:
    model = AutoModelForImageTextToText.from_pretrained(model_path, dtype=dtype, device_map="auto")
    model.requires_grad_(False)
    return model


def find_linears(
    model: PreTrainedModel,
) -> list[Linear]:
    layers = model.model.language_model.layers
    return [submodule for submodule in layers.modules() if isinstance(submodule, Linear)]
