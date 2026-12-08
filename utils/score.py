import re

from utils.type import Generation, Result

GSM8K_ANSWER_PREFIX = "Answer"
OVERTHINKING_WORDS = ("wait", "but", "however", "hmm", "wrong", "alternatively", "maybe", "perhaps")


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


def _count_overthinking_words(
    reasoning: str,
) -> int:
    words = re.findall(r"(?<![\\a-z])[a-z]+(?:'[a-z]+)?(?:-[a-z]{2,})*", reasoning.lower())
    overthinking_word_count = 0
    for word in words:
        if word in OVERTHINKING_WORDS:
            overthinking_word_count += 1
    return overthinking_word_count


def score_generation(
    generation: Generation,
    answers: list[int],
) -> Result:
    predictions = []
    for response in generation["responses"]:
        prediction = None
        if response is not None:
            prediction = _parse_gsm8k_prediction(response)
        predictions.append(prediction)
    is_corrects = [prediction == answer for prediction, answer in zip(predictions, answers)]
    overthinking_word_counts = [_count_overthinking_words(reasoning) for reasoning in generation["reasonings"]]
    return {"accuracy": sum(is_corrects) / len(is_corrects), "is_corrects": is_corrects, "predictions": predictions, "overthinking_word_counts": overthinking_word_counts, **generation}
