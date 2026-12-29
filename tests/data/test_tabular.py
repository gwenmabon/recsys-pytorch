import gzip
from pathlib import Path

import numpy as np

from recsys.data.datasets import FMDataset
from recsys.data.tabular import AVAZU_FIELDS, prepare_avazu


def write_avazu(path: Path, rows: list[dict[str, str]]) -> None:
    """Write rows in the Avazu format. The fields not given get the value "0"."""
    columns = ["id", "click", "hour", *AVAZU_FIELDS]
    lines = [",".join(columns)]
    lines += [",".join(row.get(c, "0") for c in columns) for row in rows]
    with gzip.open(path, "wt") as f:
        f.write("\n".join(lines) + "\n")


def test_prepare_avazu(tmp_path: Path) -> None:
    # Not in time order. site_id: digits only, then text that looks like a float.
    rows = [
        {"click": "1", "hour": "14102300", "site_id": "new"},
        {"click": "0", "hour": "14102100", "site_id": "85751729"},
        {"click": "1", "hour": "14102123", "site_id": "85751729"},
        {"click": "0", "hour": "14102200", "site_id": "12345e10"},
        {"click": "1", "hour": "14102101", "site_id": "12345e10"},
    ]
    write_avazu(tmp_path / "train.gz", rows)

    X, y, meta = prepare_avazu([tmp_path / "train.gz"], min_count=1)

    assert meta["splits"] == {"train": [0, 3], "val": [3, 4], "test": [4, 5]}
    assert y.tolist() == [0, 1, 1, 0, 1]
    assert X.dtype == np.int32
    assert X.shape == (5, len(meta["fields"])) == (5, 22)

    names = list(meta["fields"])
    local = X - np.array(meta["offsets"])
    # Two train values, then "new" is unknown at test time.
    assert meta["fields"]["site_id"] == 3
    site = local[:, names.index("site_id")]
    assert site[0] == site[2] != site[1] == site[3]
    assert site[4] == 0
    # Hours 0, 1 and 23 are in train.
    assert meta["fields"]["hour_of_day"] == 4
    assert (local >= 0).all()
    assert (local < np.array(list(meta["fields"].values()))).all()
    assert meta["n_values"] == sum(meta["fields"].values())
    # The temporary file is gone.
    assert [p.name for p in tmp_path.iterdir()] == ["train.gz"]

    idx, label = FMDataset(X, y)[1]
    assert idx.tolist() == X[1].tolist()
    assert label.item() == 1.0
