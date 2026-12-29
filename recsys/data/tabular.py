import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from recsys.data.splits import split_by_day

AVAZU_FIELDS = (
    "C1",
    "banner_pos",
    "site_id",
    "site_domain",
    "site_category",
    "app_id",
    "app_domain",
    "app_category",
    "device_id",
    "device_ip",
    "device_model",
    "device_type",
    "device_conn_type",
    *(f"C{i}" for i in range(14, 22)),
)


def encode_field(
    values: pl.Series, n_train: int, min_count: int
) -> tuple[np.ndarray, int]:
    """Map the values of one field to integers, with a vocabulary from train only.

    Index 0 is "other": values seen fewer than min_count times in the first
    n_train rows, values never seen there, and missing values. The kept values
    follow from 1, the most frequent first.

    Returns:
        The (n_rows,) int32 indices and the size of the vocabulary, "other"
        included.
    """
    values = values.alias("value")
    vocab = (
        values[:n_train]
        .drop_nulls()
        .value_counts(name="count")
        .filter(pl.col("count") >= min_count)
        .sort(["count", "value"], descending=[True, False])
        .get_column("value")
    )
    if len(vocab) == 0:
        return np.zeros(len(values), dtype=np.int32), 1
    codes = values.replace_strict(
        vocab,
        pl.Series(np.arange(1, len(vocab) + 1, dtype=np.int32)),
        default=0,
        return_dtype=pl.Int32,
    )
    return codes.fill_null(0).to_numpy(), len(vocab) + 1


def prepare_avazu(
    csv_paths: list[Path],
    min_count: int = 10,
    n_val_days: int = 1,
    n_test_days: int = 1,
    n_rows: int | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Turn the labeled Avazu files into field indices, labels and metadata.

    The files are read as one table, so any split between them is lost. Rows are
    sorted by time, and the splits are whole days: the last n_test_days
    for test, the n_val_days before for val, the rest for train. The date itself
    is not a field, because no test day exists in train: only the hour of the
    day is kept. The row id is dropped.

    With n_rows, only that many rows are kept, drawn at random over all the days.
    The vocabulary is then built from the kept rows, so it is smaller too.

    The files are first converted to a temporary Parquet file next to the first
    one, so that the fields can be encoded one at a time.

    Returns:
        X: (n_rows, n_fields) int32 indices, already shifted by the field offsets.
        y: (n_rows,) float32 labels.
        meta: fields (name to vocabulary size), offsets, n_values, n_rows,
            min_count, and splits (name to [start, stop] rows of X and y).
    """
    # Every column as text: some ids are only digits, or look like 12345e10.
    lazy = pl.scan_csv(csv_paths, infer_schema=False)
    missing = {"click", "hour", *AVAZU_FIELDS} - set(lazy.collect_schema().names())
    if missing:
        raise ValueError(f"{csv_paths[0]} has no column {', '.join(sorted(missing))}")

    with tempfile.TemporaryDirectory(dir=csv_paths[0].parent) as tmp:
        parquet = Path(tmp) / "avazu.parquet"
        lazy.select("click", "hour", *AVAZU_FIELDS).sink_parquet(parquet)

        def read(name: str) -> pl.Series:
            return pl.read_parquet(parquet, columns=[name]).get_column(name)

        hour = read("hour").cast(pl.Int32).to_numpy()  # YYMMDDHH
        order = np.argsort(hour, kind="stable")
        if n_rows is not None:
            rng = np.random.default_rng(seed)
            order = order[np.sort(rng.choice(len(order), n_rows, replace=False))]
        hour = hour[order]
        splits = split_by_day(hour // 100, n_val_days, n_test_days)
        n_train = splits["train"][1]

        y = read("click").cast(pl.Float32).to_numpy()[order]
        names = ("hour_of_day", *AVAZU_FIELDS)
        X = np.empty((len(y), len(names)), dtype=np.int32)
        fields: dict[str, int] = {}
        offsets: list[int] = []
        n_values = 0
        for f, name in enumerate(names):
            if name == "hour_of_day":
                values = pl.Series(hour % 100)
            else:
                values = read(name)[order]
            codes, size = encode_field(values, n_train, min_count)
            X[:, f] = codes + n_values
            fields[name] = size
            offsets.append(n_values)
            n_values += size

    meta = {
        "fields": fields,
        "offsets": offsets,
        "n_values": n_values,
        "n_rows": len(y),
        "min_count": min_count,
        "splits": {name: list(bounds) for name, bounds in splits.items()},
    }
    return X, y, meta
