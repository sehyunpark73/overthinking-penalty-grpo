from dataclasses import dataclass
from statistics import mean
import time

from simple_parsing import parse
import torch

from utils.dataset import GSM8K_NUM_TEST_PROBLEMS, load_gsm8k, make_gsm8k_prompt
from utils.format import format_duration
from utils.generate import generate
from utils.hub import download_model, has_result, save_result
from utils.path import extract_model_name, make_result_hub_path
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

    missing_seeds = [seed for seed in config.seeds if not has_result(make_result_hub_path("gsm8k", config.model_hub_path, is_train=False, num_problems=config.num_problems, max_generation_len=config.max_generation_len, seed=seed))]
    if not missing_seeds:
        print(f"{config.model_hub_path} already evaluated")
        return
    if config.num_problems > GSM8K_NUM_TEST_PROBLEMS:
        raise ValueError(f"num_problems must be at most {GSM8K_NUM_TEST_PROBLEMS}")

    problems = load_gsm8k(is_train=False)
    prompts = [make_gsm8k_prompt(question) for question in problems["questions"][: config.num_problems]]
    answers = problems["answers"][: config.num_problems]
    model_name = extract_model_name(config.model_hub_path)
    model_path = model_name
    if config.model_hub_path.split("/")[0] != "bf16":
        model_path = download_model(config.model_hub_path)
    generations = generate(model_path, model_name, prompts, missing_seeds, config.max_generation_len)

    for seed, generation in zip(missing_seeds, generations):
        result = score_generation(generation, answers)
        print(f"seed {seed} accuracy {result['accuracy']:.2%} reasoning len {mean(result['reasoning_lens']):.0f} truncated {mean(result['is_truncateds']):.2%}")
        save_result(result, make_result_hub_path("gsm8k", config.model_hub_path, is_train=False, num_problems=config.num_problems, max_generation_len=config.max_generation_len, seed=seed))
    print(f"time {format_duration(time.perf_counter() - start_time)} memory {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")


if __name__ == "__main__":
    main()
