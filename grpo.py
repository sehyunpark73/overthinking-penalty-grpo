from dataclasses import dataclass
import random
from statistics import mean
import time

from simple_parsing import parse
import torch
from torch import Tensor
from torch.nn import Module
from torch.nn.functional import log_softmax
from torch.nn.utils import parametrize
from torch.optim import AdamW
from transformers import AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase, set_seed

from nvfp4 import quantize_nvfp4
from utils.dataset import GSM8K_NUM_TRAIN_PROBLEMS, load_gsm8k, make_gsm8k_prompt
from utils.format import format_duration
from utils.generate import generate_on_policy, load_vllm
from utils.hub import has_model, save_model
from utils.model import find_linears, load_model
from utils.path import make_model_hub_path
from utils.score import WORD_RATE_TOKENS, score_generation
from utils.type import Result


@dataclass
class Config:
    model_name: str = "Qwen/Qwen3.5-2B"
    word_penalty: float = 0.005
    max_word_penalty: float = 0.5
    num_problems: int = 800
    num_problems_per_checkpoint: int = 200
    learning_rate: float = 1e-7
    num_problems_per_step: int = 8
    num_completions_per_problem: int = 8
    max_generation_len: int = 16384
    seed: int = 0


class QuantizeSTE(Module):
    def forward(
        self,
        weight: Tensor,
    ) -> Tensor:
        with torch.no_grad():
            quantized_weight = quantize_nvfp4(weight)
        return weight + (quantized_weight - weight).detach()


def _load_problems(
    tokenizer: PreTrainedTokenizerBase,
    num_problems: int,
) -> tuple[list[Tensor], tuple[int, ...]]:
    problems = load_gsm8k()
    problem_indices = list(range(num_problems))
    random.shuffle(problem_indices)
    prompts, answers = zip(*[(make_gsm8k_prompt(problems["questions"][index]), problems["answers"][index]) for index in problem_indices])
    prompt_ids = [tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=True, return_tensors="pt")["input_ids"][0] for prompt in prompts]
    return prompt_ids, answers


def _register_quantize_ste(
    model: PreTrainedModel,
) -> list[Tensor]:
    weights = []
    for linear in find_linears(model):
        parametrize.register_parametrization(linear, "weight", QuantizeSTE())
        linear.parametrizations.weight.original.requires_grad_(True)
        weights.append(linear.parametrizations.weight.original)
    return weights


def _compute_rewards(
    result: Result,
    word_penalty: float,
    max_word_penalty: float,
) -> list[float]:
    rewards = []
    for is_correct, overthinking_word_count in zip(result["is_corrects"], result["overthinking_word_counts"]):
        reward = 0.0
        if is_correct:
            reward = 1.0 - min(word_penalty * overthinking_word_count, max_word_penalty)
        rewards.append(reward)
    return rewards


def _compute_advantages(
    rewards: list[float],
    num_completions_per_problem: int,
    min_reward_std: float = 1e-6,
) -> Tensor:
    group_rewards = torch.tensor(rewards).reshape(-1, num_completions_per_problem)
    means = group_rewards.mean(dim=1, keepdim=True)
    stds = group_rewards.std(dim=1, keepdim=True)
    advantages = torch.where(stds > min_reward_std, group_rewards - means, 0.0)
    return advantages.reshape(-1)


def _compute_completion_logprobs(
    model: PreTrainedModel,
    prompt_ids: Tensor,
    completion_ids: Tensor,
) -> Tensor:
    input_ids = torch.cat([prompt_ids, completion_ids])[None, :].to(model.device)
    logits = model(input_ids=input_ids, use_cache=False).logits[0, len(prompt_ids) - 1 : -1].float()
    logprobs = log_softmax(logits, dim=-1)
    return logprobs[torch.arange(len(completion_ids)), completion_ids]


@torch.no_grad()
def _save_checkpoint(
    model: PreTrainedModel,
    model_hub_path: str,
) -> None:
    linears = find_linears(model)
    for linear in linears:
        parametrize.remove_parametrizations(linear, "weight", leave_parametrized=False)
    fp32_weights = [linear.weight.clone() for linear in linears]
    for linear in linears:
        linear.weight.copy_(quantize_nvfp4(linear.weight))
    model.to(torch.bfloat16)
    save_model(model, model_hub_path)
    model.float()
    for linear, fp32_weight in zip(linears, fp32_weights):
        linear.weight.copy_(fp32_weight)
        parametrize.register_parametrization(linear, "weight", QuantizeSTE())


def main() -> None:
    start_time = time.perf_counter()
    config = parse(Config)
    model_hub_path = make_model_hub_path("grpo", config.model_name, word_penalty=config.word_penalty, max_generation_len=config.max_generation_len, num_problems=config.num_problems)

    if has_model(model_hub_path):
        print(f"{model_hub_path} already finetuned")
        return
    if config.num_problems % config.num_problems_per_step != 0 or config.num_problems_per_checkpoint % config.num_problems_per_step != 0:
        raise ValueError(f"num_problems and num_problems_per_checkpoint must be multiples of num_problems_per_step {config.num_problems_per_step}")
    if config.num_problems > GSM8K_NUM_TRAIN_PROBLEMS:
        raise ValueError(f"num_problems must be at most {GSM8K_NUM_TRAIN_PROBLEMS}")
    if config.num_completions_per_problem < 2:
        raise ValueError("num_completions_per_problem must be at least 2")
    if config.max_word_penalty >= 1:
        raise ValueError("max_word_penalty must be less than 1")

    set_seed(config.seed)
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    model = load_model(config.model_name, dtype=torch.float32)
    vllm = load_vllm(config.model_name, config.max_generation_len, config.seed)
    all_prompt_ids, all_answers = _load_problems(tokenizer, config.num_problems)
    weights = _register_quantize_ste(model)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    optimizer = AdamW(weights, lr=config.learning_rate, weight_decay=0)
    num_steps = config.num_problems // config.num_problems_per_step
    for step in range(num_steps):
        step_start_time = time.perf_counter()
        start = step * config.num_problems_per_step
        end = start + config.num_problems_per_step
        step_prompt_ids = [all_prompt_ids[index] for index in range(start, end) for _ in range(config.num_completions_per_problem)]
        step_answers = [all_answers[index] for index in range(start, end) for _ in range(config.num_completions_per_problem)]
        generation = generate_on_policy(vllm, model, step_prompt_ids, config.max_generation_len)
        result = score_generation(generation, step_answers)
        rewards = _compute_rewards(result, config.word_penalty, config.max_word_penalty)
        advantages = _compute_advantages(rewards, config.num_completions_per_problem)

        num_completion_tokens = sum(len(ids) for ids in result["completion_ids"])
        for prompt_ids, completion_ids, advantage in zip(step_prompt_ids, result["completion_ids"], advantages):
            if advantage == 0:
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logprobs = _compute_completion_logprobs(model, prompt_ids, torch.tensor(completion_ids))
            loss = -advantage * logprobs.sum() / num_completion_tokens
            loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        word_rate = WORD_RATE_TOKENS * sum(result["overthinking_word_counts"]) / sum(result["reasoning_lens"])
        print(f"step {step + 1}/{num_steps} reward {mean(rewards):.3f} accuracy {result['accuracy']:.2%} reasoning len {mean(result['reasoning_lens']):.0f} word rate {word_rate:.2f} time {format_duration(time.perf_counter() - step_start_time)} memory {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")
        torch.cuda.reset_peak_memory_stats()
        if end % config.num_problems_per_checkpoint == 0 or end == config.num_problems:
            _save_checkpoint(model, make_model_hub_path("grpo", config.model_name, word_penalty=config.word_penalty, max_generation_len=config.max_generation_len, num_problems=end))
    print(f"time {format_duration(time.perf_counter() - start_time)}")


if __name__ == "__main__":
    main()
