from itertools import accumulate

from torch import Tensor
from transformers import PreTrainedTokenizerBase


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
