from dataclasses import dataclass
from statistics import mean
import time

from simple_parsing import parse
import torch

from utils.dataset import load_gsm8k
from utils.format import format_duration
from utils.generate import generate
from utils.hub import download_model, extract_model_name, has_result, make_result_hub_path, save_result
from utils.score import score_generation


@dataclass
class Config:
    model_hub_path: str = "nvfp4/Qwen/Qwen3.5-2B"
    num_problems: int = 2000
    max_generation_len: int = 16384
    seeds: tuple[int, ...] = (0, 1, 2)


def main() -> None:
    start_time = time.perf_counter()
    config = parse(Config)

    missing_seeds = [seed for seed in config.seeds if not has_result(make_result_hub_path("gsm8k_reasoning", config.model_hub_path, num_problems=config.num_problems, max_generation_len=config.max_generation_len, seed=seed))]
    if not missing_seeds:
        print(f"{config.model_hub_path} already generated")
        return

    problems = load_gsm8k()
    prompts = problems["prompts"][: config.num_problems]
    answers = problems["answers"][: config.num_problems]
    generations = generate(download_model(config.model_hub_path), extract_model_name(config.model_hub_path), prompts, missing_seeds, config.max_generation_len)

    for seed, generation in zip(missing_seeds, generations):
        result = score_generation(generation, answers)
        print(f"seed {seed} accuracy {result['accuracy']:.2%} reasoning len {mean(result['reasoning_lens']):.0f} truncated {mean(result['is_truncateds']):.2%}")
        save_result(result, make_result_hub_path("gsm8k_reasoning", config.model_hub_path, num_problems=config.num_problems, max_generation_len=config.max_generation_len, seed=seed))
    print(f"time {format_duration(time.perf_counter() - start_time)} memory {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")


if __name__ == "__main__":
    main()
