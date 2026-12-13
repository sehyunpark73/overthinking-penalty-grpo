import logging
import os

import torch
from torch import Tensor
from torch.nn import Linear
from transformers import PreTrainedModel
from vllm import LLM, SamplingParams  # type: ignore
from vllm.outputs import CompletionOutput, RequestOutput  # type: ignore
from vllm.tokenizers import TokenizerLike  # type: ignore

from nvfp4 import quantize_nvfp4
from utils.model import download_model, extract_model_name
from utils.token import REASONING_END
from utils.type import Generation

GENERATION_CONFIG = {"Qwen/Qwen3.5-2B": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}}
VLLM_SLEEP_LEVEL = 1


def load_vllm(
    model_name: str,
    max_generation_len: int,
    seed: int,
    max_prompt_len: int = 1024,
    gpu_memory_utilization: float = 0.25,
) -> LLM:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    vllm = LLM(model_name, dtype="bfloat16", max_model_len=max_prompt_len + max_generation_len, language_model_only=True, gpu_memory_utilization=gpu_memory_utilization, enable_sleep_mode=True, seed=seed)
    vllm.sleep(level=VLLM_SLEEP_LEVEL)
    logging.getLogger("vllm").setLevel(logging.ERROR)
    return vllm


@torch.no_grad()
def _make_quantized_weights(
    model: PreTrainedModel,
) -> list[tuple[str, Tensor]]:
    quantized_weights = []
    for name, module in model.model.language_model.layers.named_modules(prefix="model.language_model.layers"):
        if isinstance(module, Linear):
            quantized_weights.append((f"{name}.weight", quantize_nvfp4(module.parametrizations.weight.original).to(torch.bfloat16)))
    return quantized_weights


def _split_completion(
    completion: CompletionOutput,
    tokenizer: TokenizerLike,
    reasoning_end_id: int,
) -> tuple[int, str, str | None]:
    completion_ids = list(completion.token_ids)
    if reasoning_end_id not in completion_ids:
        return len(completion_ids), tokenizer.decode(completion_ids, skip_special_tokens=True), None
    reasoning_len = completion_ids.index(reasoning_end_id)
    return reasoning_len, tokenizer.decode(completion_ids[:reasoning_len], skip_special_tokens=True), tokenizer.decode(completion_ids[reasoning_len + 1 :], skip_special_tokens=True)


def _make_generation(
    outputs: list[RequestOutput],
    tokenizer: TokenizerLike,
    model_name: str,
) -> Generation:
    reasoning_end_id = tokenizer.convert_tokens_to_ids(REASONING_END[model_name])
    generation: Generation = {"reasoning_lens": [], "is_truncateds": [], "reasonings": [], "responses": [], "completion_ids": []}
    for output in outputs:
        completion = output.outputs[0]
        reasoning_len, reasoning, response = _split_completion(completion, tokenizer, reasoning_end_id)
        generation["reasoning_lens"].append(reasoning_len)
        generation["is_truncateds"].append(completion.finish_reason == "length")
        generation["reasonings"].append(reasoning)
        generation["responses"].append(response)
        generation["completion_ids"].append(list(completion.token_ids))
    return generation


def generate(
    model_hub_path: str,
    prompts: list[str],
    seeds: list[int],
    max_generation_len: int,
    logit_bias: dict[int, float] | None = None,
    max_prompt_len: int = 1024,
) -> list[Generation]:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    model_name = extract_model_name(model_hub_path)
    vllm = LLM(download_model(model_hub_path), tokenizer=model_name, dtype="bfloat16", max_model_len=max_prompt_len + max_generation_len, language_model_only=True)
    all_messages = [[{"role": "user", "content": prompt}] for _ in seeds for prompt in prompts]
    sampling_params = [SamplingParams(**GENERATION_CONFIG[model_name], max_tokens=max_generation_len, seed=seed, logit_bias=logit_bias) for seed in seeds for _ in prompts]
    outputs = vllm.chat(all_messages, sampling_params, use_tqdm=True, chat_template_kwargs={"enable_thinking": True})
    return [_make_generation(outputs[start : start + len(prompts)], vllm.get_tokenizer(), model_name) for start in range(0, len(outputs), len(prompts))]


def generate_on_policy(
    vllm: LLM,
    model: PreTrainedModel,
    all_prompt_ids: list[Tensor],
    max_generation_len: int,
) -> Generation:
    vllm.wake_up()
    vllm.collective_rpc("reload_weights", kwargs={"weights_iterator": _make_quantized_weights(model)})
    vllm.reset_prefix_cache()
    token_prompts = [{"prompt_token_ids": prompt_ids.tolist()} for prompt_ids in all_prompt_ids]
    sampling_params = SamplingParams(**GENERATION_CONFIG[model.name_or_path], max_tokens=max_generation_len)
    outputs = vllm.generate(token_prompts, sampling_params, use_tqdm=False)
    vllm.sleep(level=VLLM_SLEEP_LEVEL)
    return _make_generation(outputs, vllm.get_tokenizer(), model.name_or_path)
