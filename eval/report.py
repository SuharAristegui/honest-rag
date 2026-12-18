"""Choose the refusal threshold on the validation questions and report the test results.

Writes src/honest_rag/threshold.json, docs/results.json and the two charts in docs/.
Usage: python eval/report.py      (after eval/benchmark.py)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SHOWN = 4  # passages given to the user or the LLM
BLUE, GREY, INK, MUTED = "#257de0", "#b9c2cc", "#191919", "#666666"
rng = np.random.default_rng(0)


def interval(hits: np.ndarray) -> list[float]:
    """95% bootstrap interval of a proportion or mean."""
    means = rng.choice(hits, (2000, len(hits))).mean(axis=1)
    return [round(float(x), 3) for x in np.percentile(means, [2.5, 97.5])]


def auroc(positive: np.ndarray, negative: np.ndarray) -> float:
    """Probability that an answerable question scores above an unanswerable one."""
    diff = positive[:, None] - negative[None, :]
    return float((diff > 0).mean() + (diff == 0).mean() / 2)


def best_threshold(positive: np.ndarray, negative: np.ndarray) -> float:
    """Threshold with the best average of 'answers when it should' and 'refuses when it should'."""
    options = np.unique(np.concatenate([positive, negative]))
    balance = [(positive >= t).mean() + (negative < t).mean() for t in options]
    return float(options[int(np.argmax(balance))])


def main() -> None:
    runs = json.loads((ROOT / "data" / "runs.json").read_text(encoding="utf-8"))

    def pick(split: str, kind: str) -> list[dict]:
        return [q for q in runs if q["split"] == split and q["kind"] == kind]

    def signal(questions: list[dict], name: str) -> np.ndarray:
        return np.array([q["signals"][name] for q in questions])

    answerable, missing, trick = (pick("test", k) for k in ("answerable", "missing article", "trick"))
    results: dict = {
        "questions": {"answerable": len(answerable), "missing article": len(missing), "trick": len(trick)}
    }

    results["search"] = {}
    for method in answerable[0]["ranks"]:
        ranks = np.array([q["ranks"][method] or np.inf for q in answerable])
        results["search"][method] = {
            "right passage first": round(float((ranks <= 1).mean()), 3),
            "interval": interval(ranks <= 1),
            f"right passage in top {SHOWN}": round(float((ranks <= SHOWN).mean()), 3),
            "MRR": round(float((1 / ranks).mean()), 3),
        }

    results["refusal"] = {}
    for name in answerable[0]["signals"]:
        threshold = best_threshold(
            signal(pick("validation", "answerable"), name),
            signal(pick("validation", "missing article"), name),
        )
        good, bad = signal(answerable, name), signal(missing, name)
        results["refusal"][name] = {
            "threshold": round(threshold, 3),
            "AUROC": round(auroc(good, bad), 3),
            "answers answerable questions": round(float((good >= threshold).mean()), 3),
            "refuses missing articles": round(float((bad < threshold).mean()), 3),
            "refuses trick questions": round(float((signal(trick, name) < threshold).mean()), 3),
        }
    threshold = results["refusal"]["Reranker"]["threshold"]
    (ROOT / "src" / "honest_rag" / "threshold.json").write_text(json.dumps({"threshold": threshold}) + "\n")

    said = signal(answerable, "Reranker") >= threshold
    found = np.array([(q["ranks"]["Both + reranker"] or 99) <= SHOWN for q in answerable])
    results["outcome for answerable questions"] = {
        "answered, right passage among the sources": round(float((said & found).mean()), 3),
        "answered, right passage not among the sources": round(float((said & ~found).mean()), 3),
        "refused": round(float((~said).mean()), 3),
    }
    results["median milliseconds"] = {
        step: round(float(np.median([q["ms"][step] for q in runs]))) for step in runs[0]["ms"]
    }
    DOCS.mkdir(exist_ok=True)
    (DOCS / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    plot_search(results["search"], len(answerable))
    plot_refusal(signal(answerable, "Reranker"), signal(missing, "Reranker"), threshold)


def _clean(ax) -> None:
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0, labelcolor=INK, labelsize=10)


def plot_search(search: dict, n: int) -> None:
    names = list(search)[::-1]
    values = np.array([search[m]["right passage first"] for m in names])
    limits = np.array([search[m]["interval"] for m in names])
    fig, ax = plt.subplots(figsize=(8, 3), dpi=150)
    ax.barh(names, values, height=0.55, color=[BLUE if m == "Both + reranker" else GREY for m in names])
    ax.errorbar(
        values, names, xerr=np.abs(limits.T - values), fmt="none", ecolor=MUTED, elinewidth=1, capsize=3
    )
    for y, (value, high) in enumerate(zip(values, limits[:, 1], strict=True)):
        ax.text(high + 0.015, y, f"{value:.1%}", va="center", color=INK, fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.set_title("Right passage ranked first", loc="left", fontsize=12, color=INK, weight="bold")
    ax.set_xlabel(f"{n} test questions. Lines show 95% intervals.", loc="left", color=MUTED, fontsize=9)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(DOCS / "search.png")


def plot_refusal(good: np.ndarray, bad: np.ndarray, threshold: float) -> None:
    bins = np.linspace(-12, 12, 37)
    fig, axes = plt.subplots(2, 1, figsize=(8, 4), dpi=150, sharex=True)
    for ax, values, color, label in (
        (axes[0], good, BLUE, "The answer is in the documents"),
        (axes[1], bad, "#f47230", "The answer is not in the documents"),
    ):
        ax.hist(values, bins, color=color, edgecolor="white", linewidth=0.8)
        ax.axvline(threshold, color=INK, linewidth=1, linestyle="--")
        ax.set_title(label, loc="left", fontsize=10, color=INK)
        ax.set_yticks([])
        _clean(ax)
    axes[0].text(threshold + 0.2, axes[0].get_ylim()[1] * 0.9, "answers", color=MUTED, fontsize=9)
    axes[0].text(threshold - 0.2, axes[0].get_ylim()[1] * 0.9, "refuses", color=MUTED, fontsize=9, ha="right")
    axes[1].set_xlabel(
        "Reranker score of the best passage (each bar counts test questions)", color=MUTED, fontsize=9
    )
    fig.tight_layout()
    fig.savefig(DOCS / "refusal.png")


if __name__ == "__main__":
    main()
