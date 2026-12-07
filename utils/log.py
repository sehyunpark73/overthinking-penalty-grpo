from collections.abc import Generator
from contextlib import contextmanager
import time


def _format_duration(
    duration: float,
) -> str:
    minutes, seconds = divmod(round(duration), 60)
    return f"{minutes}m{seconds:02d}s"


@contextmanager
def log_time(
    name: str,
) -> Generator[None]:
    start_time = time.perf_counter()
    yield
    print(f"{name} time {_format_duration(time.perf_counter() - start_time)}")
