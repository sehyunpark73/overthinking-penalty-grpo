from bisect import bisect_right
from dataclasses import dataclass
import re
import time
from typing import TypedDict

from simple_parsing import parse
import torch
from torch import Tensor
from transformers import AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from utils.dataset import GSM8K_NUM_TEST_PROBLEMS, load_gsm8k, make_gsm8k_prompt
from utils.format import format_time_and_memory
from utils.generate import REASONING_END
from utils.model import download_model, extract_model_name, load_model
from utils.position import decode_reasoning, find_answer_position, has_answer
from utils.result import extract_model_hub_path, has_result, load_results, make_result_hub_path, save_result
from utils.score import OVERTHINKING_WORDS
from utils.type import Problems, Result

SENTENCE_PATTERN = r"(?:^|[.?!:]\s)[\s*\-\d.)(\"'_#>]*([A-Za-z])"
FORMAT_PATTERN = r"answer:|format|instruction|constraint|last line|final line|by itself|prompt"


@dataclass
class Config:
    source_hub_paths: tuple[str, str] = (
        "gsm8k/bf16/Qwen/Qwen3.5-2B/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
        "gsm8k/nvfp4/Qwen/Qwen3.5-2B/is_train=False,num_problems=1319,max_generation_len=16384,seed=0.json",
    )
    num_problems: int = GSM8K_NUM_TEST_PROBLEMS
    bin_len: int = 500


class BranchResult(TypedDict):
    outcome: str
    reasoning_source: str
    problem_index: int
    bf16_probs: dict[str, list[float]]
    nvfp4_probs: dict[str, list[float]]
    same_top_token_ratio: float


def _split_problems(
    source_results: list[Result],
    problems: Problems,
    num_problems: int,
) -> dict[str, list[int]]:
    bf16_result, nvfp4_result = source_results
    outcome_problem_indices = {"both correct": [], "nvfp4 truncated": []}
    for problem_index, (question, answer) in enumerate(zip(problems["questions"][:num_problems], problems["answers"])):
        if has_answer(question, answer) or not bf16_result["is_corrects"][problem_index]:
            continue
        if not has_answer(bf16_result["reasonings"][problem_index], answer) or not has_answer(nvfp4_result["reasonings"][problem_index], answer):
            continue
        if nvfp4_result["is_corrects"][problem_index]:
            outcome_problem_indices["both correct"].append(problem_index)
        elif nvfp4_result["is_truncateds"][problem_index]:
            outcome_problem_indices["nvfp4 truncated"].append(problem_index)
    return outcome_problem_indices


def _find_word_ids(
    words: tuple[str, ...],
    tokenizer: PreTrainedTokenizerBase,
) -> list[int]:
    pieces = tokenizer.batch_decode([[token_id] for token_id in range(len(tokenizer))])
    return [token_id for token_id, piece in enumerate(pieces) if piece.strip(" *\"'(_").lower() in words]


def _find_lines_after_answer(
    reasoning: str,
    token_end_offsets: list[int],
    answer_position: int,
) -> list[tuple[str, int]]:
    lines = []
    seen_lines = set()
    next_line_offset = 0
    for line in reasoning.split("\n"):
        line_offset = next_line_offset
        next_line_offset += len(line) + 1
        stripped_line = line.strip(" *-").lower()
        if bisect_right(token_end_offsets, line_offset) <= answer_position or stripped_line in seen_lines:
            continue
        if not stripped_line and line_offset < len(reasoning):
            continue
        seen_lines.add(stripped_line)
        lines.append((line, line_offset))
    return lines


def _find_line_positions(
    lines: list[tuple[str, int]],
    token_end_offsets: list[int],
) -> list[int]:
    return [token_end_offsets.index(line_offset) + 1 for _, line_offset in lines if line_offset in token_end_offsets]


def _find_sentence_positions(
    lines: list[tuple[str, int]],
    token_end_offsets: list[int],
) -> tuple[list[int], list[bool]]:
    sentence_positions = []
    is_formats = []
    for line, line_offset in lines:
        is_format = re.search(FORMAT_PATTERN, line.lower()) is not None
        for match in re.finditer(SENTENCE_PATTERN, line):
            sentence_positions.append(bisect_right(token_end_offsets, line_offset + match.start(1)))
            is_formats.append(is_format)
    return sentence_positions, is_formats


@torch.no_grad()
def _compute_branch_probs(
    model: PreTrainedModel,
    prompt_ids: Tensor,
    completion_ids: list[int],
    sentence_positions: list[int],
    is_formats: list[bool],
    line_positions: list[int],
    overthinking_word_ids: list[int],
    reasoning_end_id: int,
    answer_position: int,
    bin_len: int,
) -> tuple[dict[str, list[float]], Tensor]:
    positions = torch.tensor(sentence_positions + line_positions)
    input_ids = torch.cat([prompt_ids, torch.tensor(completion_ids)])[None, :]
    logits = model(input_ids=input_ids.to(model.device), logits_to_keep=(positions + len(prompt_ids) - 1).to(model.device), use_cache=False).logits[0].float()
    sentence_probs, line_probs = logits.softmax(dim=-1).split([len(sentence_positions), len(line_positions)])
    overthinking_probs = sentence_probs[:, overthinking_word_ids].sum(dim=-1)
    is_format = torch.tensor(is_formats, device=model.device)
    bin_indices = (positions.to(model.device) - answer_position) // bin_len
    sentence_bin_indices, line_bin_indices = bin_indices.split([len(sentence_positions), len(line_positions)])
    num_bins = bin_indices.max().item() + 1
    probs = {
        "not_format_overthinking": [overthinking_probs[~is_format & (sentence_bin_indices == bin_index)].mean().item() for bin_index in range(num_bins)],
        "format_overthinking": [overthinking_probs[is_format & (sentence_bin_indices == bin_index)].mean().item() for bin_index in range(num_bins)],
        "reasoning_end": [line_probs[line_bin_indices == bin_index, reasoning_end_id].mean().item() for bin_index in range(num_bins)],
    }
    return probs, sentence_probs.argmax(dim=-1).cpu()


def main() -> None:
    start_time = time.perf_counter()
    config = parse(Config)
    model_hub_paths = [extract_model_hub_path(source_hub_path) for source_hub_path in config.source_hub_paths]
    model_name = extract_model_name(model_hub_paths[0])
    result_hub_path = make_result_hub_path("branch", model_hub_paths[1], num_problems=config.num_problems, bin_len=config.bin_len)

    if has_result(result_hub_path):
        print(f"{result_hub_path} already evaluated")
        return

    source_results = load_results(config.source_hub_paths)
    problems = load_gsm8k(is_train=False)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    overthinking_word_ids = _find_word_ids(OVERTHINKING_WORDS, tokenizer)
    reasoning_end_id = tokenizer.convert_tokens_to_ids(REASONING_END[model_name])
    bf16_model, nvfp4_model = [load_model(download_model(model_hub_path)) for model_hub_path in model_hub_paths]

    results: list[BranchResult] = []
    for outcome, problem_indices in _split_problems(source_results, problems, config.num_problems).items():
        for reasoning_source, source_result in zip(["bf16", "nvfp4"], source_results):
            for problem_index in problem_indices:
                completion_ids = source_result["completion_ids"][problem_index]
                reasoning, token_end_offsets = decode_reasoning(completion_ids, source_result["reasoning_lens"][problem_index], tokenizer)
                answer_position = find_answer_position(reasoning, token_end_offsets, problems["answers"][problem_index])
                lines = _find_lines_after_answer(reasoning, token_end_offsets, answer_position)
                line_positions = _find_line_positions(lines, token_end_offsets)
                sentence_positions, is_formats = _find_sentence_positions(lines, token_end_offsets)
                if not sentence_positions or not line_positions:
                    continue

                messages = [{"role": "user", "content": make_gsm8k_prompt(problems["questions"][problem_index])}]
                prompt_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=True, return_tensors="pt")["input_ids"][0]
                bf16_probs, bf16_top_ids = _compute_branch_probs(bf16_model, prompt_ids, completion_ids, sentence_positions, is_formats, line_positions, overthinking_word_ids, reasoning_end_id, answer_position, config.bin_len)
                nvfp4_probs, nvfp4_top_ids = _compute_branch_probs(nvfp4_model, prompt_ids, completion_ids, sentence_positions, is_formats, line_positions, overthinking_word_ids, reasoning_end_id, answer_position, config.bin_len)
                same_top_token_ratio = (bf16_top_ids == nvfp4_top_ids).float().mean().item()
                results.append({"outcome": outcome, "reasoning_source": reasoning_source, "problem_index": problem_index, "bf16_probs": bf16_probs, "nvfp4_probs": nvfp4_probs, "same_top_token_ratio": same_top_token_ratio})
            print(f"{outcome}, {reasoning_source} reasoning {format_time_and_memory(start_time)}")
    save_result(results, result_hub_path)


if __name__ == "__main__":
    main()
