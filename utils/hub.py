import json

from huggingface_hub import HfApi

REPO_NAME = "sehyunpark73/overthinking-penalty-grpo"


def _make_result_path(
    result_dir: str,
    model_hub_path: str,
    max_generation_len: int,
    seed: int,
) -> str:
    return f"{result_dir}/{model_hub_path}/max_generation_len={max_generation_len},seed={seed}.json"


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
    HfApi().upload_file(path_or_fileobj=json.dumps(result, indent=2, ensure_ascii=False).encode(), path_in_repo=path, repo_id=REPO_NAME, commit_message=f"save {path}")
    print(f"saved {path}")
