from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate
import re
from statistics import median

import matplotlib.pyplot as plt
import numpy as np
from simple_parsing import parse
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from utils.dataset import GSM8K_NUM_TEST_PROBLEMS, load_gsm8k
from utils.hub import load_result, make_model_hub_path, make_result_hub_path
from utils.plot import BASELINE_WIDTH, LINE_PANEL_WIDTH, LINE_WIDTH, METHOD_COLORS, NEUTRAL_COLOR, add_method_legend, compute_bar_panel_width, compute_figure_size, make_title, plot_bars, save_figure
from utils.score import OVERTHINKING_WORDS, WORD_PATTERN, WORD_RATE_TOKENS

NUMBER_PATTERN = r"(?<![\d.])\d+(?:,\d{3})*(?:\.\d+)?(?!\d)"
OFFSET_BINS = np.arange(-1000, 8001, 500)
LENGTH_CASES = ["정답 처음 등장 전", "정답 처음 등장 뒤"]


@dataclass
class Config:
    model_name: str = "Qwen/Qwen3.5-2B"
    methods: tuple[str, ...] = ("bf16", "nvfp4")
    max_generation_len: int = 16384
    seed: int = 0


def _find_token_positions(
    completion_ids: list[int],
    reasoning_len: int,
    answer: int,
    tokenizer: PreTrainedTokenizerBase,
) -> tuple[int, list[int]] | None:
    pieces = tokenizer.batch_decode([[token_id] for token_id in completion_ids[:reasoning_len]], skip_special_tokens=True)
    ends = list(accumulate([len(piece) for piece in pieces]))
    text = "".join(pieces)
    answer_starts = [match.start() for match in re.finditer(NUMBER_PATTERN, text) if float(match.group().replace(",", "")) == answer]
    if not answer_starts:
        return None
    word_starts = [match.start() for match in re.finditer(WORD_PATTERN, text.lower()) if match.group() in OVERTHINKING_WORDS]
    return bisect_right(ends, answer_starts[0]), [bisect_right(ends, word_start) for word_start in word_starts]


def main() -> None:
    config = parse(Config)
    results = {method: load_result(make_result_hub_path("gsm8k", make_model_hub_path(method, config.model_name), is_train=False, num_problems=GSM8K_NUM_TEST_PROBLEMS, max_generation_len=config.max_generation_len, seed=config.seed)) for method in config.methods}
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    problems = load_gsm8k(is_train=False)
    all_positions = {method: [] for method in config.methods}
    for index, (prompt, answer) in enumerate(zip(problems["prompts"], problems["answers"])):
        if not all([results[method]["is_corrects"][index] for method in config.methods]):
            continue
        if any([float(match.group().replace(",", "")) == answer for match in re.finditer(NUMBER_PATTERN, prompt)]):
            continue
        positions = {method: _find_token_positions(results[method]["completion_ids"][index], results[method]["reasoning_lens"][index], answer, tokenizer) for method in config.methods}
        if None in positions.values():
            continue
        for method in config.methods:
            answer_position, word_positions = positions[method]
            all_positions[method].append((answer_position, word_positions, results[method]["reasoning_lens"][index]))

    median_lens = {}
    word_rates = {}
    for method in config.methods:
        median_lens[method] = [median([answer_position for answer_position, _, _ in all_positions[method]]), median([reasoning_len - answer_position for answer_position, _, reasoning_len in all_positions[method]])]
        offsets = []
        num_covered_tokens = np.zeros(len(OFFSET_BINS) - 1)
        for answer_position, word_positions, reasoning_len in all_positions[method]:
            offsets += [word_position - answer_position for word_position in word_positions]
            num_covered_tokens += np.clip(np.minimum(OFFSET_BINS[1:], reasoning_len - answer_position) - np.maximum(OFFSET_BINS[:-1], -answer_position), 0, None)
        word_counts, _ = np.histogram(offsets, bins=OFFSET_BINS)
        word_rates[method] = word_counts / num_covered_tokens * WORD_RATE_TOKENS

    panel_widths = [compute_bar_panel_width(len(LENGTH_CASES), len(config.methods)), LINE_PANEL_WIDTH]
    fig, axes = plt.subplots(1, 2, figsize=compute_figure_size(panel_widths), width_ratios=panel_widths, layout="constrained")
    plot_bars(axes[0], LENGTH_CASES, median_lens, "{:.0f}")
    axes[0].set_title("reasoning token 수 중앙값")
    axes[0].set_ylabel("token 수")
    for method in config.methods:
        axes[1].plot((OFFSET_BINS[:-1] + OFFSET_BINS[1:]) / 2, word_rates[method], color=METHOD_COLORS[method], linewidth=LINE_WIDTH)
    axes[1].axvline(0, color=NEUTRAL_COLOR, linestyle="--", linewidth=BASELINE_WIDTH)
    axes[1].set_title("정답 처음 등장 전후 overthinking 단어")
    axes[1].set_xlabel("정답 처음 등장 뒤 token 수")
    axes[1].set_ylabel("1000 token당 빈도")

    fig.suptitle(make_title(config.model_name, f"overthinking 단어 위치 ({len(all_positions[config.methods[0]])}문제)"))
    add_method_legend(fig, list(config.methods))
    save_figure(fig, config.model_name, "gsm8k_positions")


if __name__ == "__main__":
    main()
