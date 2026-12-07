from dataclasses import dataclass
from statistics import mean

from simple_parsing import parse

from utils.dataset import load_gsm8k
from utils.generate import generate
from utils.hub import download_model, has_result, save_result
from utils.path import extract_model_name
from utils.score import score_generation

RESULT_DIR = "gsm8k_reasoning"


@dataclass
class Config:
    model_hub_path: str = "nvfp4/Qwen/Qwen3.5-2B"
    num_problems: int = 2000
    max_generation_len: int = 16384
    seeds: tuple[int, ...] = (0, 1, 2)


def main() -> None:
    config = parse(Config)
    model_name = extract_model_name(config.model_hub_path)
    result_dir = f"{RESULT_DIR}/num_problems={config.num_problems}"

    missing_seeds = [seed for seed in config.seeds if not has_result(result_dir, config.model_hub_path, config.max_generation_len, seed)]
    if not missing_seeds:
        print(f"{config.model_hub_path} already generated")
        return

    problems = load_gsm8k("train")
    prompts = problems["prompts"][: config.num_problems]
    answers = problems["answers"][: config.num_problems]
    prompt_lists = [prompts for _ in missing_seeds]
    generations = generate(download_model(config.model_hub_path), model_name, prompt_lists, missing_seeds, config.max_generation_len)

    for seed, generation in zip(missing_seeds, generations):
        result = score_generation(generation, answers)
        print(f"{config.model_hub_path} seed {seed} accuracy {result['accuracy']:.2%} reasoning len {mean(result['reasoning_lens']):.0f} truncated {mean(result['is_truncateds']):.2%}")
        save_result(result_dir, config.model_hub_path, config.max_generation_len, seed, result)


if __name__ == "__main__":
    main()
