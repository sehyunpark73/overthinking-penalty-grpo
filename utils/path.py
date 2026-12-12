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


def extract_method(
    model_hub_path: str,
) -> str:
    return model_hub_path.split("/")[0]


def extract_model_name(
    model_hub_path: str,
) -> str:
    return "/".join(model_hub_path.split("/")[1:3])


def extract_model_hub_path(
    result_hub_path: str,
) -> str:
    return "/".join(result_hub_path.split("/")[1:-1])
