import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from utils.model import REPO_NAME
from utils.type import Result


def make_result_hub_path(
    experiment_name: str,
    model_hub_path: str,
    **settings: object,
) -> str:
    settings_text = ",".join([f"{name}={value}" for name, value in settings.items()])
    return f"{experiment_name}/{model_hub_path}/{settings_text}.json"


def extract_model_hub_path(
    result_hub_path: str,
) -> str:
    return "/".join(result_hub_path.split("/")[1:-1])


def has_result(
    result_hub_path: str,
) -> bool:
    return HfApi().file_exists(REPO_NAME, result_hub_path)


def load_results(
    result_hub_paths: tuple[str, ...],
) -> list[Result]:
    return [json.loads(Path(hf_hub_download(REPO_NAME, result_hub_path)).read_text()) for result_hub_path in result_hub_paths]


def save_result(
    result: Result | list,
    result_hub_path: str,
) -> None:
    HfApi().create_repo(REPO_NAME, private=False, exist_ok=True)
    HfApi().upload_file(path_or_fileobj=json.dumps(result, indent=2, ensure_ascii=False).encode(), path_in_repo=result_hub_path, repo_id=REPO_NAME, commit_message=f"save {result_hub_path}")
    print(f"saved {result_hub_path}")
