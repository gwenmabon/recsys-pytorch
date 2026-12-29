import numpy as np


def split_by_day(
    days: np.ndarray, n_val_days: int = 1, n_test_days: int = 1
) -> dict[str, tuple[int, int]]:
    """Cut rows sorted by day into train, val and test, with whole days in each.

    Args:
        days: (n_rows,) day of each row, in increasing order.
        n_val_days: number of days just before the test days.
        n_test_days: number of days at the end.

    Returns:
        The (start, stop) row range of train, val and test.
    """
    if n_val_days < 1 or n_test_days < 1:
        raise ValueError("val and test need at least one day each")
    if (days[1:] < days[:-1]).any():
        raise ValueError("days must be sorted")
    unique_days = np.unique(days)
    n_train_days = len(unique_days) - n_val_days - n_test_days
    if n_train_days < 1:
        raise ValueError(f"not enough days to split: {len(unique_days)}")
    val_start = int(np.searchsorted(days, unique_days[n_train_days]))
    test_start = int(np.searchsorted(days, unique_days[n_train_days + n_val_days]))
    return {
        "train": (0, val_start),
        "val": (val_start, test_start),
        "test": (test_start, len(days)),
    }
