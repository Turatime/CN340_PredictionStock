TASKS = ('t1_price', 't2_direction', 't3_parity')


def history(ticker: str) -> list[dict]:
    return []


def latest_by_task(ticker: str) -> dict[str, dict | None]:
    return {task: None for task in TASKS}


def metrics(ticker: str) -> dict[str, float | None]:
    return {
        'mae': None,
        'mape_pct': None,
        'direction_accuracy_pct': None,
        'parity_accuracy_pct': None,
    }
