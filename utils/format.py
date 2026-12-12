import time

import torch


def format_duration(
    duration: float,
) -> str:
    minutes, seconds = divmod(round(duration), 60)
    return f"{minutes}m{seconds:02d}s"


def format_time_and_memory(
    start_time: float,
) -> str:
    return f"time {format_duration(time.perf_counter() - start_time)} memory {torch.cuda.max_memory_allocated() / 2**30:.1f}GB"
