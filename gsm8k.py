from dataclasses import dataclass
from statistics import mean
import time

from simple_parsing import parse

from utils.dataset import GSM8K_NUM_TEST_PROBLEMS, load_gsm8k, make_gsm8k_prompt
from utils.format import format_time_and_memory
from utils.generate import generate
from utils.result import has_result, make_result_hub_path, save_result
from utils.score import score_generation


@dataclass
class Config:
    model_hub_path: str = "nvfp4/Qwen/Qwen3.5-2B"
    num_problems: int = GSM8K_NUM_TEST_PROBLEMS
    max_generation_len: int = 16384
    seeds: tuple[int, ...] = (0, 1, 2)


def main() -> None:
    start_time = time.perf_counter()
    config = parse(Config)
    result_hub_paths = {seed: make_result_hub_path("gsm8k", config.model_hub_path, is_train=False, num_problems=config.num_problems, max_generation_len=config.max_generation_len, seed=seed) for seed in config.seeds}

    missing_seeds = [seed for seed in config.seeds if not has_result(result_hub_paths[seed])]
    if not missing_seeds:
        print(f"{config.model_hub_path} already evaluated")
        return

    problems = load_gsm8k(is_train=False)
    prompts = [make_gsm8k_prompt(question) for question in problems["questions"][: config.num_problems]]
    answers = problems["answers"][: config.num_problems]
    generations = generate(config.model_hub_path, prompts, missing_seeds, config.max_generation_len)

    for seed, generation in zip(missing_seeds, generations):
        result = score_generation(generation, answers)
        print(f"seed {seed} accuracy {result['accuracy']:.2%} reasoning len {mean(result['reasoning_lens']):.0f} truncated {mean(result['is_truncateds']):.2%}")
        save_result(result, result_hub_paths[seed])
    print(format_time_and_memory(start_time))


if __name__ == "__main__":
    main()
