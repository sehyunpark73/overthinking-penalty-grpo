from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi, snapshot_download
import torch
from torch.nn import Linear
from transformers import AutoModelForImageTextToText, PreTrainedModel

REPO_NAME = "sehyunpark73/overthinking-penalty-grpo"


def make_model_hub_path(
    method: str,
    model_name: str,
    **settings: object,
) -> str:
    if not settings:
        return f"{method}/{model_name}"
    settings_text = ",".join([f"{name}={value}" for name, value in settings.items()])
    return f"{method}/{model_name}/{settings_text}"


def extract_model_name(
    model_hub_path: str,
) -> str:
    return "/".join(model_hub_path.split("/")[1:3])


def has_model(
    model_hub_path: str,
) -> bool:
    return HfApi().file_exists(REPO_NAME, f"{model_hub_path}/config.json")


def download_model(
    model_hub_path: str,
) -> str:
    if model_hub_path.startswith("bf16/"):
        return snapshot_download(extract_model_name(model_hub_path))
    return str(Path(snapshot_download(REPO_NAME, allow_patterns=[f"{model_hub_path}/*.json", f"{model_hub_path}/model*.safetensors"])) / model_hub_path)


def save_model(
    model: PreTrainedModel,
    model_hub_path: str,
) -> None:
    HfApi().create_repo(REPO_NAME, private=False, exist_ok=True)
    with TemporaryDirectory() as directory:
        model.save_pretrained(directory)
        HfApi().upload_folder(folder_path=directory, path_in_repo=model_hub_path, repo_id=REPO_NAME, commit_message=f"save {model_hub_path}")
    print(f"saved {model_hub_path}")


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
    return [module for module in layers.modules() if isinstance(module, Linear)]
