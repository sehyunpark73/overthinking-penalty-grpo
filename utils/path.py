def make_model_hub_path(
    method: str,
    model_name: str,
) -> str:
    return f"{method}/{model_name}"


def extract_model_name(
    model_hub_path: str,
) -> str:
    _, organization, name = model_hub_path.split("/")[:3]
    return f"{organization}/{name}"
