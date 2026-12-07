from dataclasses import dataclass
from statistics import mean

from simple_parsing import parse

from utils.dataset import load_gsm8k
from utils.generate import generate
from utils.hub import has_result, save_result
from utils.path import make_model_hub_path
from utils.score import score_generation

RESULT_DIR = "gsm8k_reasoning"


@dataclass
class Config:
    model_name: str = "Qwen/Qwen3.5-0.8B"
    max_generation_len: int = 16384
    seeds: tuple[int, ...] = (0, 1, 2)


def main() -> None:
    config = parse(Config)
    model_hub_path = make_model_hub_path("bf16", config.model_name)

    missing_seeds = [seed for seed in config.seeds if not has_result(RESULT_DIR, model_hub_path, config.max_generation_len, seed)]
    if not missing_seeds:
        print(f"{model_hub_path} already generated")
        return

    problems = load_gsm8k("train")
    prompt_lists = [problems["prompts"] for _ in missing_seeds]
    generations = generate(config.model_name, prompt_lists, missing_seeds, config.max_generation_len)

    for seed, generation in zip(missing_seeds, generations):
        result = score_generation(generation, problems["answers"])
        print(f"{model_hub_path} seed {seed} accuracy {result['accuracy']:.2%} reasoning len {mean(result['reasoning_lens']):.0f} truncated {mean(result['is_truncateds']):.2%}")
        save_result(RESULT_DIR, model_hub_path, config.max_generation_len, seed, result)


if __name__ == "__main__":
    main()
