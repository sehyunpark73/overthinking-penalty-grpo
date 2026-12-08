import os

from vllm import LLM, SamplingParams  # type: ignore
from vllm.outputs import CompletionOutput, RequestOutput  # type: ignore
from vllm.tokenizers import TokenizerLike  # type: ignore

from utils.type import Generation

GENERATION_CONFIG = {"Qwen/Qwen3.5-2B": {"sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}, "reasoning_end": "</think>"}}


def _split_completion(
    completion: CompletionOutput,
    tokenizer: TokenizerLike,
    reasoning_end_id: int,
) -> tuple[int, str, str | None]:
    token_ids = list(completion.token_ids)
    if reasoning_end_id not in token_ids:
        return len(token_ids), tokenizer.decode(token_ids, skip_special_tokens=True), None
    reasoning_len = token_ids.index(reasoning_end_id)
    return reasoning_len, tokenizer.decode(token_ids[:reasoning_len], skip_special_tokens=True), tokenizer.decode(token_ids[reasoning_len + 1 :], skip_special_tokens=True)


def _make_generation(
    outputs: list[RequestOutput],
    tokenizer: TokenizerLike,
    model_name: str,
) -> Generation:
    reasoning_end_id = tokenizer.convert_tokens_to_ids(GENERATION_CONFIG[model_name]["reasoning_end"])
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
    model_path: str,
    model_name: str,
    prompts: list[str],
    seeds: list[int],
    max_generation_len: int,
    max_model_len: int = 40960,
) -> list[Generation]:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    vllm = LLM(model_path, tokenizer=model_name, dtype="bfloat16", max_model_len=max_model_len, language_model_only=True)
    messages = [[{"role": "user", "content": prompt}] for _ in seeds for prompt in prompts]
    sampling_params = [SamplingParams(**GENERATION_CONFIG[model_name]["sampling"], max_tokens=max_generation_len, seed=seed) for seed in seeds for _ in prompts]
    outputs = vllm.chat(messages, sampling_params, use_tqdm=True, chat_template_kwargs={"enable_thinking": True})
    return [_make_generation(outputs[start : start + len(prompts)], vllm.get_tokenizer(), model_name) for start in range(0, len(outputs), len(prompts))]
