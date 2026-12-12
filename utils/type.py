from typing import TypedDict


class Problems(TypedDict):
    questions: list[str]
    answers: list[int]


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
