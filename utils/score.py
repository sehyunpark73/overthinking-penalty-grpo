import re

GSM8K_ANSWER_PREFIX = "Answer"


def _parse_gsm8k_prediction(
    response: str,
) -> float | None:
    text = re.split(rf"{GSM8K_ANSWER_PREFIX}\s*[:：]", response)[-1]
    numbers = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    if not numbers:
        numbers = re.findall(r"-?\d+(?:\.\d+)?", response.replace(",", ""))
    if not numbers:
        return None
    return float(numbers[-1])


def score_generation(
    generation: dict,
    answers: list[int],
) -> dict:
    predictions = []
    for response in generation["responses"]:
        prediction = None
        if response is not None:
            prediction = _parse_gsm8k_prediction(response)
        predictions.append(prediction)
    is_corrects = [prediction == answer for prediction, answer in zip(predictions, answers)]
    return {"accuracy": sum(is_corrects) / len(is_corrects), "is_corrects": is_corrects, "predictions": predictions, **generation}
