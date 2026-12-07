"""Aggregate the runs of k=0,1,2 into the comparison tables and figures (validation only).

    python report.py                        # reads runs/k*/metrics.json (+ runs/benchmark.json)
    python report.py --runs runs --out results

Writes to --out (small files, meant to be committed): comparison.md/.csv, per_class.md,
top_confusions.md, confusion_k*.png, curves.png, and a copy of every raw metrics file.
Tables need only the standard library + numpy; figures need matplotlib (skipped if missing).
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np


def load_runs(runs_dir):
    runs = {}
    for path in sorted(Path(runs_dir).glob("k*/metrics.json")):
        m = json.loads(path.read_text())
        runs[m["config"]["k"]] = m
    return dict(sorted(runs.items()))


def best_epoch_row(m):
    return m["history"][m["best_epoch"] - 1]


def mean_epoch_time(m):
    times = [h["epoch_time_s"] for h in m["history"] if "epoch_time_s" in h]
    return sum(times) / len(times) if times else m["train_time_s"] / m["epochs_run"]


def data_wait_share(m):
    wait = [h["data_wait_s"] for h in m["history"] if "data_wait_s" in h]
    times = [h["epoch_time_s"] for h in m["history"] if "epoch_time_s" in h]
    return 100 * sum(wait) / sum(times) if wait and sum(times) else None


def fmt(v, spec="", suffix=""):
    return "n/a" if v is None else f"{v:{spec}}{suffix}"


def comparison_rows(runs, bench):
    """(label, [value per k]) rows; every value is already formatted."""
    def per_k(fn):
        return [fn(m) for m in runs.values()]

    rows = [
        ("Total parameters", per_k(lambda m: f"{m['parameters']['total']:,}")),
        ("Trainable parameters", per_k(lambda m: f"{m['parameters']['trainable']:,}")),
        ("Trainable (% of total)", per_k(
            lambda m: f"{100 * m['parameters']['trainable'] / m['parameters']['total']:.2f}")),
        ("**Validation accuracy**", per_k(lambda m: f"**{m['val']['acc']:.4f}**")),
        ("Validation macro-F1", per_k(lambda m: f"{m['val']['macro_f1']:.4f}")),
        ("Validation loss", per_k(lambda m: f"{m['val']['loss']:.4f}")),
        ("Train accuracy (best epoch)", per_k(lambda m: f"{best_epoch_row(m)['train_acc']:.4f}")),
        ("Train - val accuracy (best epoch)", per_k(
            lambda m: f"{best_epoch_row(m)['train_acc'] - best_epoch_row(m)['val_acc']:+.4f}")),
        ("Best epoch", per_k(lambda m: str(m["best_epoch"]))),
        ("Epochs run (max %d)" % next(iter(runs.values()))["config"]["epochs"],
         per_k(lambda m: str(m["epochs_run"]))),
        ("Training time (min)", per_k(lambda m: f"{m['train_time_s'] / 60:.1f}")),
        ("Training time per epoch (s)", per_k(lambda m: f"{mean_epoch_time(m):.1f}")),
        ("Time waiting for data (% of epoch)", per_k(
            lambda m: fmt(data_wait_share(m), ".0f", " %"))),
        ("Peak GPU memory, real run (GB)", per_k(lambda m: fmt(m["peak_gpu_mem_gb"]))),
        ("GPU", per_k(lambda m: m["env"]["gpu"])),
    ]
    if bench:
        res = bench["results"]
        def from_bench(key, spec=""):
            return [fmt(res[str(k)][key], spec) if str(k) in res else "n/a" for k in runs]
        rows += [
            ("Synthetic step time (ms, no data loading)", from_bench("step_ms", ".1f")),
            ("Synthetic throughput (clips/s)", from_bench("clips_per_s", ".1f")),
            ("Synthetic peak GPU memory (GB)", from_bench("peak_gpu_mem_gb")),
        ]
    return rows


def write_comparison(runs, bench, out):
    rows = comparison_rows(runs, bench)
    head = ["Metric"] + [f"k={k}" for k in runs]
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    md += ["| " + " | ".join([label, *values]) + " |" for label, values in rows]
    (out / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with open(out / "comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(head)
        writer.writerows([[label.replace("*", ""), *[v.replace("*", "") for v in values]]
                          for label, values in rows])


def write_per_class(runs, out):
    classes = next(iter(runs.values()))["config"]["classes"]
    head = ["Class", "Support"] + [f"{name} k={k}" for k in runs for name in ("P", "R", "F1")]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for c in classes:
        cells = [c, str(int(next(iter(runs.values()))["val"]["report"][c]["support"]))]
        for m in runs.values():
            r = m["val"]["report"][c]
            cells += [f"{r['precision']:.2f}", f"{r['recall']:.2f}", f"{r['f1-score']:.2f}"]
        lines.append("| " + " | ".join(cells) + " |")
    (out / "per_class.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_top_confusions(runs, out, top=5):
    lines = []
    for k, m in runs.items():
        classes, cm = m["config"]["classes"], np.array(m["val"]["confusion_matrix"])
        pairs = [(cm[i, j], classes[i], classes[j])
                 for i in range(len(cm)) for j in range(len(cm)) if i != j and cm[i, j] > 0]
        pairs.sort(reverse=True)
        lines.append(f"### k={k}  ({int(cm.sum() - np.trace(cm))} errors of {int(cm.sum())})")
        lines += [f"- {n}x  {t} -> {p}" for n, t, p in pairs[:top]] or ["- no errors"]
        lines.append("")
    (out / "top_confusions.md").write_text("\n".join(lines), encoding="utf-8")


def plot_confusions(runs, out, plt):
    for k, m in runs.items():
        classes, cm = m["config"]["classes"], np.array(m["val"]["confusion_matrix"])
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        for i in range(len(cm)):
            for j in range(len(cm)):
                if cm[i, j]:
                    ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                            color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Validation confusion matrix, k={k} "
                     f"(acc {m['val']['acc']:.3f}; colour = row-normalised)")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(out / f"confusion_k{k}.png", dpi=150)
        plt.close(fig)


def plot_curves(runs, out, plt):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for (k, m), color in zip(runs.items(), ("tab:blue", "tab:orange", "tab:green")):
        epochs = [h["epoch"] for h in m["history"]]
        for ax, key in zip(axes, ("loss", "acc")):
            ax.plot(epochs, [h[f"train_{key}"] for h in m["history"]], color=color, label=f"k={k} train")
            ax.plot(epochs, [h[f"val_{key}"] for h in m["history"]], color=color, ls="--", label=f"k={k} val")
            ax.axvline(m["best_epoch"], color=color, ls=":", alpha=0.5)
    for ax, key in zip(axes, ("Loss", "Accuracy")):
        ax.set_xlabel("Epoch")
        ax.set_ylabel(key)
        ax.set_title(f"{key} (dotted line = selected epoch)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    runs = load_runs(args.runs)
    if not runs:
        raise SystemExit(f"No {args.runs}/k*/metrics.json found; run train.py first.")
    bench_path = Path(args.runs) / "benchmark.json"
    bench = json.loads(bench_path.read_text()) if bench_path.exists() else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    write_comparison(runs, bench, out)
    write_per_class(runs, out)
    write_top_confusions(runs, out)
    for k in runs:  # raw numbers next to the tables, so the repo holds the evidence
        shutil.copy(Path(args.runs) / f"k{k}" / "metrics.json", out / f"metrics_k{k}.json")
        pred = Path(args.runs) / f"k{k}" / "val_predictions.csv"
        if pred.exists():
            shutil.copy(pred, out / f"val_predictions_k{k}.csv")
    if bench:
        shutil.copy(bench_path, out / "benchmark.json")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: tables written, figures skipped (pip install matplotlib)")
    else:
        plot_confusions(runs, out, plt)
        plot_curves(runs, out, plt)

    print((out / "comparison.md").read_text(encoding="utf-8"))
    print(f"strategies found: {list(runs)} -> {out}/")


if __name__ == "__main__":
    main()
