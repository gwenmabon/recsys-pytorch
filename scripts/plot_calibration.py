import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot predicted vs observed rates.")
    parser.add_argument(
        "--input", type=Path, default=DOCS_DIR / "results_avazu_calibration.json"
    )
    parser.add_argument("--output", type=Path, default=DOCS_DIR / "calibration.png")
    args = parser.parse_args()
    calibration = json.loads(args.input.read_text())

    top = max(max(c["predicted"] + c["observed"]) for c in calibration.values()) * 1.08
    plt.rcParams.update({"font.family": "sans-serif", "text.color": "#191919"})
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 7.8), sharex=True, sharey=True)
    for ax, (name, curve) in zip(axes.flat, calibration.items()):
        ax.plot([0, top], [0, top], color="#666666", linewidth=1, linestyle="--")
        ax.plot(
            curve["predicted"],
            curve["observed"],
            color="#257de0",
            linewidth=2,
            marker="o",
            markersize=7,
            markeredgecolor="white",
        )
        ax.set_title(name, loc="left", fontsize=11, fontweight="bold")
        ax.set(xlim=(0, top), ylim=(0, top), aspect="equal")
        ax.xaxis.set_major_formatter("{x:.0%}")
        ax.yaxis.set_major_formatter("{x:.0%}")
        ax.grid(color="#e7e7e7", linewidth=0.8)
        ax.tick_params(length=0, labelcolor="#666666")
        ax.spines[:].set_visible(False)
    fig.supxlabel("Predicted click rate", fontsize=10)
    fig.supylabel("Observed click rate", fontsize=10)
    fig.suptitle(
        "Calibration on the test day, by decile of the score\n"
        "(dashed line: perfect calibration)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(args.output, dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
