import json
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi, snapshot_download
from transformers import PreTrainedModel

from utils.path import extract_model_name, make_model_hub_path

REPO_NAME = "sehyunpark73/overthinking-penalty-grpo"


def _make_result_path(
    result_dir: str,
    model_hub_path: str,
    max_generation_len: int,
    seed: int,
) -> str:
    return f"{result_dir}/{model_hub_path}/max_generation_len={max_generation_len},seed={seed}.json"


def download_model(
    model_hub_path: str,
) -> str:
    model_name = extract_model_name(model_hub_path)
    if model_hub_path == make_model_hub_path("bf16", model_name):
        return model_name
    return str(Path(snapshot_download(REPO_NAME, allow_patterns=[f"{model_hub_path}/*.json", f"{model_hub_path}/model*.safetensors"])) / model_hub_path)


def save_model(
    model_hub_path: str,
    model: PreTrainedModel,
) -> None:
    HfApi().create_repo(REPO_NAME, private=False, exist_ok=True)
    with TemporaryDirectory() as directory:
        model.save_pretrained(directory)
        HfApi().upload_folder(folder_path=directory, path_in_repo=model_hub_path, repo_id=REPO_NAME, commit_message=f"save {model_hub_path}")
    print(f"saved {model_hub_path}")


def has_result(
    result_dir: str,
    model_hub_path: str,
    max_generation_len: int,
    seed: int,
) -> bool:
    return HfApi().file_exists(REPO_NAME, _make_result_path(result_dir, model_hub_path, max_generation_len, seed))


def save_result(
    result_dir: str,
    model_hub_path: str,
    max_generation_len: int,
    seed: int,
    result: dict,
) -> None:
    path = _make_result_path(result_dir, model_hub_path, max_generation_len, seed)
    HfApi().create_repo(REPO_NAME, private=False, exist_ok=True)
    HfApi().upload_file(path_or_fileobj=json.dumps(result, indent=2, ensure_ascii=False).encode(), path_in_repo=path, repo_id=REPO_NAME, commit_message=f"save {path}")
    print(f"saved {path}")
