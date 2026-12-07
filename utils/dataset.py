from typing import Literal, TypeAlias

from datasets import load_dataset

GSM8K_PROMPT = """Solve this math problem. Give the reasoning steps before giving the final answer on the last line by itself in the format of "Answer:". Do not add anything other than the integer answer after "Answer:".\n\n{question}"""

Split: TypeAlias = Literal["train", "test"]


def load_gsm8k(
    split: Split,
) -> dict[str, list]:
    problems = {"prompts": [], "answers": []}
    for row in load_dataset("openai/gsm8k", "main", split=split):
        answer = int(row["answer"].split("####")[-1].replace(",", ""))
        problems["prompts"].append(GSM8K_PROMPT.format(question=row["question"]))
        problems["answers"].append(answer)
    return problems
