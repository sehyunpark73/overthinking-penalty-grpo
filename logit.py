from dataclasses import dataclass
from statistics import mean
import time

from simple_parsing import parse
from transformers import AutoTokenizer

from utils.dataset import GSM8K_NUM_TEST_PROBLEMS, load_gsm8k, make_gsm8k_prompt
from utils.format import format_time_and_memory
from utils.generate import generate
from utils.model import extract_model_name
from utils.result import has_result, make_result_hub_path, save_result
from utils.score import OVERTHINKING_WORDS, score_generation
from utils.token import REASONING_END, find_word_ids


@dataclass
class Config:
    model_hub_path: str = "nvfp4/Qwen/Qwen3.5-2B"
    word_logit_penalty: float = 0.0
    reasoning_end_logit_bonus: float = 0.0
    num_problems: int = GSM8K_NUM_TEST_PROBLEMS
    max_generation_len: int = 16384
    seed: int = 0


def main() -> None:
    start_time = time.perf_counter()
    config = parse(Config)
    logit_model_hub_path = f"{config.model_hub_path}/word_logit_penalty={config.word_logit_penalty},reasoning_end_logit_bonus={config.reasoning_end_logit_bonus}"
    result_hub_path = make_result_hub_path("logit", logit_model_hub_path, is_train=False, num_problems=config.num_problems, max_generation_len=config.max_generation_len, seed=config.seed)

    if has_result(result_hub_path):
        print(f"{logit_model_hub_path} already evaluated")
        return

    model_name = extract_model_name(config.model_hub_path)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    logit_bias = {word_id: -config.word_logit_penalty for word_id in find_word_ids(OVERTHINKING_WORDS, tokenizer)}
    logit_bias[tokenizer.convert_tokens_to_ids(REASONING_END[model_name])] = config.reasoning_end_logit_bonus
    problems = load_gsm8k(is_train=False)
    prompts = [make_gsm8k_prompt(question) for question in problems["questions"][: config.num_problems]]
    answers = problems["answers"][: config.num_problems]
    generation = generate(config.model_hub_path, prompts, [config.seed], config.max_generation_len, logit_bias)[0]

    result = score_generation(generation, answers)
    print(f"seed {config.seed} accuracy {result['accuracy']:.2%} reasoning len {mean(result['reasoning_lens']):.0f} truncated {mean(result['is_truncateds']):.2%}")
    save_result(result, result_hub_path)
    print(format_time_and_memory(start_time))


if __name__ == "__main__":
    main()
