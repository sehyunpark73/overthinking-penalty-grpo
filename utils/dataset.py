from datasets import load_dataset

GSM8K_NUM_TEST_PROBLEMS = 1319
GSM8K_NUM_TRAIN_PROBLEMS = 7473
GSM8K_INSTRUCTION = """Solve this math problem. Give the reasoning steps before giving the final answer on the last line by itself in the format of "Answer:". Do not add anything other than the integer answer after "Answer:"."""


def load_gsm8k(
    is_train: bool = True,
) -> dict[str, list]:
    split = "test"
    if is_train:
        split = "train"
    problems = {"questions": [], "answers": []}
    for row in load_dataset("openai/gsm8k", "main", split=split):
        answer = int(row["answer"].split("####")[-1].replace(",", ""))
        problems["questions"].append(row["question"])
        problems["answers"].append(answer)
    return problems


def make_gsm8k_prompt(
    question: str,
) -> str:
    return f"{GSM8K_INSTRUCTION}\n\n{question}"
