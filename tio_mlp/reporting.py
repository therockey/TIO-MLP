"""Zapis artefaktów i wykresy (matplotlib w trybie bezokienkowym)."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import Config


def save_table_csv(path: Path | str, rows: Iterable[dict]) -> None:
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_history_csv(path: Path | str, history: Iterable[dict]) -> None:
    save_table_csv(path, history)


def save_confusion_csv(
    path: Path | str, matrix: list[list[int]] | np.ndarray, class_names: list[str]
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.asarray(matrix)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\pred", *class_names])
        for name, row in zip(class_names, matrix):
            writer.writerow([name, *row.tolist()])


def save_predictions_csv(
    path: Path | str,
    targets: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    confidence = probs.max(axis=1) if len(probs) else np.empty(0)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample", "true", "pred", "confidence"])
        for index, (target, pred, conf) in enumerate(zip(targets, preds, confidence)):
            writer.writerow([index, int(target), int(pred), f"{float(conf):.6f}"])


def plot_history(history: list[dict], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        return
    epochs = [row["epoch"] for row in history]

    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], marker="o", label="trening")
    axes[0].plot(epochs, [row["val_loss"] for row in history], marker="o", label="walidacja")
    axes[0].set_title("Strata")
    axes[0].set_xlabel("epoka")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [row["train_accuracy"] for row in history], marker="o", label="trening")
    axes[1].plot(epochs, [row["val_accuracy"] for row in history], marker="o", label="walidacja")
    axes[1].set_title("Dokładność")
    axes[1].set_xlabel("epoka")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, [row["val_macro_f1"] for row in history], marker="o", color="tab:green")
    axes[2].set_title("Walidacyjne macro-F1")
    axes[2].set_xlabel("epoka")
    axes[2].set_ylim(0.0, 1.02)
    axes[2].grid(alpha=0.3)

    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_confusion_matrix(
    matrix: np.ndarray,
    class_names: list[str],
    path: Path | str,
    normalize: bool = True,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.asarray(matrix, dtype=np.float64)
    row_sums = matrix.sum(axis=1, keepdims=True)
    display = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums > 0)
    if not normalize:
        display = matrix

    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(display, cmap="Blues", vmin=0.0, vmax=1.0 if normalize else None)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    ticks = np.arange(len(class_names))
    axis.set_xticks(ticks)
    axis.set_yticks(ticks)
    axis.set_xticklabels(class_names)
    axis.set_yticklabels(class_names)
    axis.set_xlabel("Klasa przewidziana")
    axis.set_ylabel("Klasa rzeczywista")
    axis.set_title("Macierz pomyłek" + (" (znormalizowana)" if normalize else ""))

    threshold = display.max() * 0.55 if display.size else 0.0
    for row in range(display.shape[0]):
        for col in range(display.shape[1]):
            value = display[row, col]
            text = f"{value:.2f}" if normalize else f"{int(value)}"
            axis.text(
                col,
                row,
                text,
                ha="center",
                va="center",
                fontsize=7,
                color="white" if value > threshold else "black",
            )

    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _format_pm(mean: float, std: float, percent: bool = True) -> str:
    if percent:
        return f"{mean * 100:.2f}% ± {std * 100:.2f} pp"
    return f"{mean:.4f} ± {std:.4f}"


def plot_suite_comparison(
    rows: list[dict],
    suite: str,
    path: Path | str,
    metric: str = "test_macro_f1",
) -> None:
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda row: row[f"{metric}_mean"], reverse=True)
    labels = [row["variant"] for row in ordered]
    means = np.array([row[f"{metric}_mean"] for row in ordered])
    stds = np.array([row[f"{metric}_std"] for row in ordered])

    figure, axis = plt.subplots(figsize=(max(8, len(labels) * 0.9), 4.8))
    positions = np.arange(len(labels))
    axis.bar(positions, means, yerr=stds, capsize=4, color="tab:blue", alpha=0.85)
    axis.axhline(1.0 / 10.0, color="tab:red", linestyle="--", linewidth=1, label="losowo (10%)")
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, rotation=25, ha="right")
    axis.set_ylabel("macro-F1" if "f1" in metric else "dokładność")
    axis.set_title(f"Zestaw „{suite}”: {metric} na zbiorze testowym (średnia ± odch. std.)")
    axis.set_ylim(max(0.0, means.min() - 0.05), min(1.0, means.max() + 0.05))
    axis.grid(axis="y", alpha=0.3)
    axis.legend()
    for position, mean, std in zip(positions, means, stds):
        axis.text(position, mean + std + 0.004, f"{mean * 100:.2f}%", ha="center", fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_suite_curves(
    histories: dict[str, list[list[dict]]],
    suite: str,
    path: Path | str,
) -> None:
    """Walidacyjna dokładność i strata w kolejnych epokach (średnia po ziarnach)."""
    if not histories:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    lowest_acc = 1.0
    for variant, runs in histories.items():
        runs = [run for run in runs if run]
        if not runs:
            continue
        epochs = min(len(run) for run in runs)
        x = np.arange(1, epochs + 1)
        accuracy = np.mean([[row["val_accuracy"] for row in run[:epochs]] for run in runs], axis=0)
        loss = np.mean([[row["val_loss"] for row in run[:epochs]] for run in runs], axis=0)
        lowest_acc = min(lowest_acc, float(accuracy[min(2, epochs - 1):].min()))
        axes[0].plot(x, accuracy * 100, marker=".", label=variant)
        axes[1].plot(x, loss, marker=".", label=variant)
    axes[0].set_title(f"{suite}: dokładność walidacyjna [%]")
    axes[0].set_ylim(max(lowest_acc * 100 - 0.5, 90.0), 99.5)
    axes[1].set_title(f"{suite}: strata walidacyjna")
    for axis in axes:
        axis.set_xlabel("epoka")
        axis.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def _markdown_table(rows: list[dict]) -> list[str]:
    lines = [
        "| Wariant | Konfiguracja | Parametry | Accuracy | Precyzja | Czułość | Macro-F1 "
        "| Test loss | Najl. epoka | Gap train-val | Czas |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        configuration = (
            f"hidden={row['hidden_sizes']}, akt={row['activation']}, "
            f"opt={row['optimizer']}, lr={row['lr']:g}, bs={row['batch_size']}, "
            f"dropout={row['dropout']:g}, bn={row['batchnorm']}, aug={row['augment']}"
        )
        if row.get("scheduler", "none") != "none":
            configuration += f", sched={row['scheduler']}"
        if float(row.get("label_smoothing", 0.0)) > 0:
            configuration += f", ls={float(row['label_smoothing']):g}"
        lines.append(
            "| {variant} | {configuration} | {params} | {acc} | {prec} | {rec} | {f1} "
            "| {loss:.4f} | {epoch:.1f} | {gap:.2f} pp | {seconds:.0f} s |".format(
                variant=row["variant"],
                configuration=configuration,
                params=f"{int(row['parameters_mean']):,}".replace(",", " "),
                acc=_format_pm(row["test_accuracy_mean"], row["test_accuracy_std"]),
                prec=_format_pm(row["test_macro_precision_mean"], row["test_macro_precision_std"]),
                rec=_format_pm(row["test_macro_recall_mean"], row["test_macro_recall_std"]),
                f1=_format_pm(row["test_macro_f1_mean"], row["test_macro_f1_std"]),
                loss=row["test_loss_mean"],
                epoch=row["best_epoch_mean"],
                gap=row["train_val_gap_mean"] * 100,
                seconds=row["train_seconds_mean"],
            )
        )
    return lines


def _per_class_table(rows: list[dict], num_classes: int = 10) -> list[str]:
    header = "| Wariant | " + " | ".join(f"F1 {index}" for index in range(num_classes)) + " |"
    lines = [header, "|---" * (num_classes + 1) + "|"]
    for row in rows:
        values = [row[f"test_f1_{index}_mean"] * 100 for index in range(num_classes)]
        worst = int(np.argmin(values))
        cells = [
            f"**{value:.2f}**" if index == worst else f"{value:.2f}"
            for index, value in enumerate(values)
        ]
        lines.append(f"| {row['variant']} | " + " | ".join(cells) + " |")
    return lines


def _top_confusions(matrix: np.ndarray, runs: int, top: int = 5) -> str:
    off = np.asarray(matrix, dtype=np.float64).copy()
    np.fill_diagonal(off, 0)
    order = np.argsort(-off.ravel())[:top]
    parts = []
    for flat in order:
        true, pred = divmod(int(flat), off.shape[1])
        if off[true, pred] <= 0:
            break
        parts.append(f"{true}→{pred} ({off[true, pred] / runs:.1f})")
    errors = off.sum() / runs
    return f"średnio {errors:.0f} błędów na model; najczęstsze pomyłki: " + ", ".join(parts)


def write_report(
    path: Path | str,
    suites: list[str],
    summary_rows: list[dict],
    cfg: Config,
    run_root: Path | str,
    repeats: int,
    confusions: dict[str, list[list[int]]] | None = None,
) -> None:
    """Tworzy raport Markdown z tabelami, wykresami i automatycznymi obserwacjami."""
    path = Path(path)
    run_root = Path(run_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    confusions = confusions or {}

    lines: list[str] = [
        "# Raport z eksperymentów — MNIST MLP / DNN",
        "",
        "## Konfiguracja bazowa",
        "",
        f"- {cfg.describe()}",
        f"- podział: walidacja={cfg.val_size}, ziarno podziału={cfg.split_seed}",
        f"- liczba powtórzeń na wariant: {repeats}",
        "",
        "Model jest wybierany na podstawie walidacyjnego macro-F1, a wszystkie",
        "podane niżej metryki są liczone na **nietkniętym zbiorze testowym**.",
        "Wartości to średnia ± odchylenie standardowe po powtórzeniach; precyzja,",
        "czułość i F1 są uśrednione makro po klasach. „Gap train-val” to różnica",
        "dokładności trening - walidacja w wybranej epoce (miara przeuczenia; przy",
        "augmentacji dokładność treningowa jest liczona na zniekształconych obrazach).",
        "Strata testowa przy label smoothing nie jest porównywalna z pozostałymi.",
        "",
        "## Zestawy eksperymentów",
        "",
    ]

    for suite in suites:
        rows = [row for row in summary_rows if row["suite"] == suite]
        if not rows:
            continue
        rows = sorted(rows, key=lambda row: row["test_macro_f1_mean"], reverse=True)
        lines.append(f"### {suite}")
        lines.append("")
        lines.extend(_markdown_table(rows))
        lines.append("")
        for plot_name, title in (
            (f"comparison_{suite}.png", "Porównanie"),
            (f"curves_{suite}.png", "Krzywe walidacyjne"),
        ):
            if (run_root / plot_name).exists():
                lines.append(f"![{title} {suite}]({plot_name})")
                lines.append("")
        lines.append("F1 per klasa (%, pogrubiona najsłabsza klasa wariantu):")
        lines.append("")
        lines.extend(_per_class_table(rows))
        lines.append("")
        best = rows[0]
        worst = rows[-1]
        spread = (best["test_macro_f1_mean"] - worst["test_macro_f1_mean"]) * 100
        lines.append(
            f"Najlepszy wariant: **{best['variant']}** "
            f"(macro-F1 {_format_pm(best['test_macro_f1_mean'], best['test_macro_f1_std'])}). "
            f"Różnica macro-F1 między najlepszym i najgorszym wariantem: "
            f"**{spread:.2f} pp**."
        )
        matrix = confusions.get(f"{suite}/{best['variant']}")
        if matrix is not None:
            lines.append("")
            lines.append(
                f"Macierz pomyłek najlepszego wariantu (suma po ziarnach): "
                f"{_top_confusions(np.asarray(matrix), int(best['runs']))}."
            )
            plot_name = f"confusion_{suite}_best.png"
            if (run_root / plot_name).exists():
                lines.append("")
                lines.append(f"![Macierz pomyłek {suite}]({plot_name})")
        lines.append("")

    if summary_rows:
        best_overall = max(summary_rows, key=lambda row: row["test_macro_f1_mean"])
        lines.extend(
            [
                "## Wnioski automatyczne",
                "",
                (
                    f"- Najlepszy wynik w całym badaniu: **{best_overall['suite']} / "
                    f"{best_overall['variant']}** — accuracy "
                    f"{_format_pm(best_overall['test_accuracy_mean'], best_overall['test_accuracy_std'])}, "
                    f"macro-F1 {_format_pm(best_overall['test_macro_f1_mean'], best_overall['test_macro_f1_std'])}."
                ),
                (
                    "- Różnice mniejsze niż około 0,2–0,3 pp należy traktować ostrożnie; "
                    "przy pojedynczym ziarnie mogą wynikać z wariancji inicjalizacji i kolejności danych."
                ),
                (
                    "- Pełne, szczegółowe metryki (precision/recall/F1 per klasa) oraz macierze "
                    "pomyłek znajdują się w katalogach poszczególnych uruchomień (`metrics.json`)."
                ),
                "",
                "## Pliki",
                "",
                "- `runs.csv` — wyniki każdego uruchomienia (każde ziarno osobno),",
                "- `summary.csv` — agregacja średnia ± odchylenie standardowe,",
                "- `comparison_*.png` — wykresy porównawcze, `curves_*.png` — krzywe walidacyjne,",
                "- `confusion_*_best.png` — macierz pomyłek najlepszego wariantu zestawu,",
                "- `*/**/metrics.json` — metryki, macierz pomyłek i informacje o modelu.",
                "",
            ]
        )

    path.write_text("\n".join(lines), encoding="utf-8")
