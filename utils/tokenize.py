from itertools import accumulate

from torch import Tensor
from transformers import PreTrainedTokenizerBase

REASONING_END = {"Qwen/Qwen3.5-2B": "</think>"}


def tokenize_prompt(
    prompt: str,
    tokenizer: PreTrainedTokenizerBase,
) -> Tensor:
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=True, return_tensors="pt")["input_ids"][0]


def decode_reasoning(
    completion_ids: list[int],
    reasoning_len: int,
    tokenizer: PreTrainedTokenizerBase,
) -> tuple[str, list[int]]:
    pieces = tokenizer.batch_decode([[token_id] for token_id in completion_ids[:reasoning_len]], skip_special_tokens=True)
    token_end_offsets = list(accumulate([len(piece) for piece in pieces]))
    return "".join(pieces), token_end_offsets


def find_reasoning_end_id(
    model_name: str,
    tokenizer: PreTrainedTokenizerBase,
) -> int:
    return tokenizer.convert_tokens_to_ids(REASONING_END[model_name])


def find_word_ids(
    words: tuple[str, ...],
    tokenizer: PreTrainedTokenizerBase,
) -> list[int]:
    pieces = tokenizer.batch_decode([[token_id] for token_id in range(len(tokenizer))])
    return [token_id for token_id, piece in enumerate(pieces) if piece.strip(" *\"'(_").lower() in words]
