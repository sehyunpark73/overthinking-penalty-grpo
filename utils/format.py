def format_duration(
    duration: float,
) -> str:
    minutes, seconds = divmod(round(duration), 60)
    return f"{minutes}m{seconds:02d}s"
