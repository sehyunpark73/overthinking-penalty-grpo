import json
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from transformers import PreTrainedModel

from utils.type import Result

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


def make_result_hub_path(
    experiment_name: str,
    model_hub_path: str,
    **settings: object,
) -> str:
    settings_text = ",".join([f"{name}={value}" for name, value in settings.items()])
    return f"{experiment_name}/{model_hub_path}/{settings_text}.json"


def extract_model_name(
    model_hub_path: str,
) -> str:
    return "/".join(model_hub_path.split("/")[1:3])


def extract_model_hub_path(
    result_hub_path: str,
) -> str:
    return "/".join(result_hub_path.split("/")[1:-1])


def has_model(
    model_hub_path: str,
) -> bool:
    return HfApi().file_exists(REPO_NAME, f"{model_hub_path}/config.json")


def download_model(
    model_hub_path: str,
) -> str:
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


def has_result(
    result_hub_path: str,
) -> bool:
    return HfApi().file_exists(REPO_NAME, result_hub_path)


def load_results(
    result_hub_paths: tuple[str, ...],
) -> list[Result]:
    return [json.loads(Path(hf_hub_download(REPO_NAME, result_hub_path)).read_text()) for result_hub_path in result_hub_paths]


def save_result(
    result: Result,
    result_hub_path: str,
) -> None:
    HfApi().create_repo(REPO_NAME, private=False, exist_ok=True)
    HfApi().upload_file(path_or_fileobj=json.dumps(result, indent=2, ensure_ascii=False).encode(), path_in_repo=result_hub_path, repo_id=REPO_NAME, commit_message=f"save {result_hub_path}")
    print(f"saved {result_hub_path}")
