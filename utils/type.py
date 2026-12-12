from typing import TypedDict


class Generation(TypedDict):
    reasoning_lens: list[int]
    is_truncateds: list[bool]
    reasonings: list[str]
    responses: list[str | None]
    completion_ids: list[list[int]]


class Result(Generation):
    accuracy: float
    is_corrects: list[bool]
    predictions: list[float | None]
    overthinking_word_counts: list[int]


class BranchResult(TypedDict):
    outcome: str
    reasoning_source: str
    problem_index: int
    bf16_probs: dict[str, float]
    nvfp4_probs: dict[str, float]
    same_top_token_ratio: float
