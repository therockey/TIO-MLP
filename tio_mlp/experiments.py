"""Zestawy eksperymentów i agregacja wyników.

Każdy wariant zmienia dokładnie jeden element względem konfiguracji bazowej,
dzięki czemu można przypisać obserwowane różnice do konkretnego hiperparametru.
Każdy wariant jest powtarzany z różnymi ziarnami inicjalizacji i kolejności danych
(ziarno podziału danych pozostaje stałe).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Config
from .pipeline import run_training
from .reporting import (
    plot_confusion_matrix,
    plot_suite_comparison,
    plot_suite_curves,
    save_table_csv,
    write_report,
)
from .utils import format_seconds, timestamp


@dataclass(frozen=True)
class Variant:
    name: str
    overrides: dict


def _architecture() -> list[Variant]:
    return [
        Variant("64", {"hidden_sizes": (64,)}),
        Variant("128", {"hidden_sizes": (128,)}),
        Variant("256-128", {"hidden_sizes": (256, 128)}),
        Variant("512-256", {"hidden_sizes": (512, 256)}),
        Variant("256-128-64", {"hidden_sizes": (256, 128, 64)}),
    ]


def _activation() -> list[Variant]:
    return [
        Variant("relu", {"activation": "relu"}),
        Variant("leaky_relu", {"activation": "leaky_relu"}),
        Variant("gelu", {"activation": "gelu"}),
        Variant("tanh", {"activation": "tanh"}),
        Variant("sigmoid", {"activation": "sigmoid"}),
    ]


def _optimizer() -> list[Variant]:
    return [
        Variant("adam", {"optimizer": "adam", "lr": 1e-3}),
        Variant("adamw", {"optimizer": "adamw", "lr": 1e-3}),
        Variant(
            "sgd_momentum_lr0.05",
            {"optimizer": "sgd", "lr": 0.05, "momentum": 0.9},
        ),
    ]


def _learning_rate() -> list[Variant]:
    return [
        Variant("lr1e-4", {"lr": 1e-4}),
        Variant("lr3e-4", {"lr": 3e-4}),
        Variant("lr1e-3", {"lr": 1e-3}),
        Variant("lr3e-3", {"lr": 3e-3}),
        Variant("lr1e-2", {"lr": 1e-2}),
    ]


def _batch_size() -> list[Variant]:
    return [
        Variant("bs32", {"batch_size": 32}),
        Variant("bs64", {"batch_size": 64}),
        Variant("bs128", {"batch_size": 128}),
        Variant("bs256", {"batch_size": 256}),
    ]


def _augmentation() -> list[Variant]:
    return [
        Variant("none", {"augment": "none"}),
        Variant("affine", {"augment": "affine"}),
        Variant("rotation", {"augment": "rotation"}),
    ]


def _dropout() -> list[Variant]:
    return [
        Variant("do0.0", {"dropout": 0.0}),
        Variant("do0.2", {"dropout": 0.2}),
        Variant("do0.5", {"dropout": 0.5}),
    ]


def _batchnorm() -> list[Variant]:
    return [
        Variant("off", {"batchnorm": False}),
        Variant("on", {"batchnorm": True}),
    ]


def _seeds() -> list[Variant]:
    return [Variant("baseline", {})]


# --- zadanie 5: głęboka sieć ---------------------------------------------------
# Zestawy zadania 5 ustawiają jawnie wszystkie badane czynniki (architektura,
# aktywacja, dropout, BN, augmentacja, scheduler), więc nie zależą od wartości
# tych opcji podanych w CLI. Z CLI pochodzą: epoki, batch, lr, optymalizator.

MLP_HIDDEN = (256, 128)  # bazowe MLP z zadania 4
DEEP4_HIDDEN = (512, 256, 128, 64)
DEEP6_HIDDEN = (512, 512, 256, 256, 128, 64)

_COMMON = {"augment": "none", "scheduler": "none", "label_smoothing": 0.0}
PLAIN = {**_COMMON, "activation": "relu", "dropout": 0.0, "batchnorm": False}
# główna konfiguracja DNN: 6 warstw ukrytych + BatchNorm + Dropout
DNN = {**_COMMON, "hidden_sizes": DEEP6_HIDDEN, "activation": "relu", "dropout": 0.2, "batchnorm": True}


def _depth() -> list[Variant]:
    depths = (("2L", MLP_HIDDEN), ("4L", DEEP4_HIDDEN), ("6L", DEEP6_HIDDEN))
    plain = [Variant(f"{name}_plain", {**PLAIN, "hidden_sizes": h}) for name, h in depths]
    regularized = [
        Variant(f"{name}_bn_do0.2", {**DNN, "hidden_sizes": h}) for name, h in depths
    ]
    return plain + regularized


def _regularization() -> list[Variant]:
    deep = {**PLAIN, "hidden_sizes": DEEP6_HIDDEN}
    return [
        Variant("none", deep),
        Variant("do0.2", {**deep, "dropout": 0.2}),
        Variant("do0.5", {**deep, "dropout": 0.5}),
        Variant("bn", {**deep, "batchnorm": True}),
        Variant("bn_do0.2", {**deep, "batchnorm": True, "dropout": 0.2}),
    ]


def _activation_deep() -> list[Variant]:
    return [
        Variant(name, {**DNN, "activation": name})
        for name in ("relu", "gelu", "silu", "elu", "tanh", "sigmoid")
    ]


def _training_strategy() -> list[Variant]:
    return [
        Variant("constant_lr", DNN),
        Variant("cosine", {**DNN, "scheduler": "cosine"}),
        Variant("plateau", {**DNN, "scheduler": "plateau"}),
        Variant("label_smoothing0.1", {**DNN, "label_smoothing": 0.1}),
    ]


def _dnn_vs_mlp() -> list[Variant]:
    mlp = {**PLAIN, "hidden_sizes": MLP_HIDDEN}
    return [
        Variant("mlp", mlp),
        Variant("mlp_affine", {**mlp, "augment": "affine"}),
        Variant("dnn", DNN),
        Variant("dnn_affine", {**DNN, "augment": "affine"}),
    ]


def _final() -> list[Variant]:
    """Oba modele z najlepszą strategią uczenia: augmentacja affine + cosine lr."""
    best = {"augment": "affine", "scheduler": "cosine"}
    return [
        Variant("mlp_affine_cosine", {**PLAIN, "hidden_sizes": MLP_HIDDEN, **best}),
        Variant("dnn_affine_cosine", {**DNN, **best}),
    ]


SUITES: dict[str, Callable[[], list[Variant]]] = {
    "architecture": _architecture,
    "activation": _activation,
    "optimizer": _optimizer,
    "learning_rate": _learning_rate,
    "batch_size": _batch_size,
    "augmentation": _augmentation,
    "dropout": _dropout,
    "batchnorm": _batchnorm,
    "seeds": _seeds,
    "depth": _depth,
    "regularization": _regularization,
    "activation_deep": _activation_deep,
    "training_strategy": _training_strategy,
    "dnn_vs_mlp": _dnn_vs_mlp,
    "final": _final,
}
SUITE_NAMES = tuple(SUITES)
ALL_SUITES = tuple(name for name in SUITES if name != "seeds")
# grupy zestawów odpowiadające zadaniom
SUITE_GROUPS: dict[str, tuple[str, ...]] = {
    "all": ALL_SUITES,
    "zad4": ("architecture", "activation", "optimizer", "learning_rate", "batch_size", "augmentation"),
    "zad5": ("depth", "regularization", "activation_deep", "training_strategy", "dnn_vs_mlp", "final"),
}

NUM_CLASSES = 10
PER_CLASS_F1 = tuple(f"test_f1_{index}" for index in range(NUM_CLASSES))

AGGREGATED_METRICS = (
    "test_accuracy",
    "test_macro_precision",
    "test_macro_recall",
    "test_macro_f1",
    "test_weighted_f1",
    "test_loss",
    "val_accuracy",
    "val_macro_f1",
    "train_val_gap",
    "train_seconds",
    "best_epoch",
    "parameters",
    *PER_CLASS_F1,
)


def _expand_suites(suites: list[str]) -> list[str]:
    expanded: list[str] = []
    for suite in suites:
        if suite in SUITE_GROUPS:
            expanded.extend(SUITE_GROUPS[suite])
        elif suite in SUITES:
            expanded.append(suite)
        else:
            raise ValueError(
                f"Nieznany zestaw: {suite!r}. Dostępne: {SUITE_NAMES} + {tuple(SUITE_GROUPS)}"
            )
    # usuń duplikaty, zachowując kolejność
    return list(dict.fromkeys(expanded))


def _train_val_gap(result: dict) -> float:
    """Różnica dokładności trening - walidacja w wybranej (najlepszej) epoce."""
    history = result["history"]
    if not history:
        return 0.0
    row = history[max(result["best_epoch"], 1) - 1]
    return float(row["train_accuracy"] - row["val_accuracy"])


def _run_row(suite: str, variant: Variant, seed: int, result: dict, cfg: Config) -> dict:
    test = result["test"]
    val = result["val"]
    row = {
        "suite": suite,
        "variant": variant.name,
        "seed": seed,
        "hidden_sizes": "-".join(str(size) for size in cfg.hidden_sizes),
        "activation": cfg.activation,
        "dropout": cfg.dropout,
        "batchnorm": cfg.batchnorm,
        "optimizer": cfg.optimizer,
        "lr": cfg.lr,
        "weight_decay": cfg.weight_decay,
        "batch_size": cfg.batch_size,
        "augment": cfg.augment,
        "scheduler": cfg.scheduler,
        "label_smoothing": cfg.label_smoothing,
        "parameters": result["model_parameters"],
        "best_epoch": result["best_epoch"],
        "epochs_run": result["epochs_run"],
        "train_seconds": result["train_seconds"],
        "train_val_gap": _train_val_gap(result),
        "val_loss": result["val_loss"],
        "val_accuracy": val["accuracy"],
        "val_macro_f1": val["macro_f1"],
        "test_loss": result["test_loss"],
        "test_accuracy": test["accuracy"],
        "test_macro_precision": test["macro_precision"],
        "test_macro_recall": test["macro_recall"],
        "test_macro_f1": test["macro_f1"],
        "test_weighted_f1": test["weighted_f1"],
    }
    for index in range(NUM_CLASSES):
        row[f"test_f1_{index}"] = test["per_class"][str(index)]["f1"]
    row["run_dir"] = result["run_dir"]
    return row


def _aggregate(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["suite"], row["variant"]), []).append(row)

    summary: list[dict] = []
    for (suite, variant), group in grouped.items():
        first = group[0]
        entry = {
            "suite": suite,
            "variant": variant,
            "runs": len(group),
            "hidden_sizes": first["hidden_sizes"],
            "activation": first["activation"],
            "dropout": first["dropout"],
            "batchnorm": first["batchnorm"],
            "optimizer": first["optimizer"],
            "lr": first["lr"],
            "batch_size": first["batch_size"],
            "augment": first["augment"],
            "scheduler": first["scheduler"],
            "label_smoothing": first["label_smoothing"],
        }
        for metric in AGGREGATED_METRICS:
            values = np.asarray([float(row[metric]) for row in group], dtype=np.float64)
            entry[f"{metric}_mean"] = float(values.mean())
            entry[f"{metric}_std"] = float(values.std(ddof=0))
        summary.append(entry)
    return summary


def _print_summary(summary: list[dict]) -> None:
    print("\nPodsumowanie (test, średnia ± odch. std.):")
    print(f"{'zestaw':<18} {'wariant':<20} {'accuracy':>20} {'macro-F1':>20}")
    print("-" * 82)
    for suite in dict.fromkeys(row["suite"] for row in summary):
        rows = sorted(
            [row for row in summary if row["suite"] == suite],
            key=lambda row: row["test_macro_f1_mean"],
            reverse=True,
        )
        for row in rows:
            print(
                f"{row['suite']:<18} {row['variant']:<20} "
                f"{row['test_accuracy_mean'] * 100:>7.2f}% ± {row['test_accuracy_std'] * 100:>4.2f} "
                f"{row['test_macro_f1_mean'] * 100:>7.2f}% ± {row['test_macro_f1_std'] * 100:>4.2f}"
            )


def _config_key(cfg: Config) -> str:
    """Klucz identycznej konfiguracji (bez nazwy) do ponownego użycia wyników."""
    payload = cfg.to_dict()
    payload.pop("name", None)
    payload.pop("quiet", None)
    return json.dumps(payload, sort_keys=True)


def run_suite(
    cfg: Config,
    suites: list[str],
    repeats: int = 3,
    experiment_name: str = "",
    log: Callable[[str], None] | None = None,
) -> Path:
    """Uruchamia wybrane zestawy eksperymentów i zapisuje zbiorczy raport.

    Ta sama konfiguracja (np. bazowy DNN) występuje w kilku zestawach. Trening
    jest deterministyczny, więc identyczna konfiguracja z tym samym ziarnem jest
    trenowana tylko raz, a jej wynik jest używany ponownie w kolejnych zestawach.
    """
    cfg.validate()
    if repeats < 1:
        raise ValueError("Liczba powtórzeń musi być >= 1")
    suites = _expand_suites(suites)
    if log is None:
        log = (lambda message: None) if cfg.quiet else print

    base_name = experiment_name or "_".join(suites)
    root = Path(cfg.output_dir) / "experiments" / f"{base_name}_{timestamp()}"
    root.mkdir(parents=True, exist_ok=True)
    log(f"Katalog eksperymentów: {root}")
    log(f"Zestawy: {', '.join(suites)} | powtórzenia: {repeats}")

    rows: list[dict] = []
    cache: dict[str, dict] = {}
    confusions: dict[tuple[str, str], np.ndarray] = {}
    histories: dict[tuple[str, str], list[list[dict]]] = {}
    total_runs = sum(len(SUITES[suite]()) for suite in suites) * repeats
    run_index = 0
    reused = 0

    for suite in suites:
        for variant in SUITES[suite]():
            key_variant = (suite, variant.name)
            for repeat in range(repeats):
                run_index += 1
                seed = cfg.seed + repeat * 1000
                run_cfg = cfg.replace(
                    seed=seed,
                    name=f"{suite}__{variant.name}__seed{seed}",
                    **variant.overrides,
                )
                run_cfg.validate()
                key = _config_key(run_cfg)
                if key in cache:
                    result = cache[key]
                    reused += 1
                    log(
                        f"\n[{run_index}/{total_runs}] {suite} / {variant.name} | seed={seed} "
                        f"| identyczna konfiguracja już wytrenowana -> {result['run_dir']}"
                    )
                else:
                    run_dir = root / suite / variant.name / f"seed_{seed}"
                    log(
                        f"\n[{run_index}/{total_runs}] {suite} / {variant.name} "
                        f"| powtórzenie {repeat + 1}/{repeats} | seed={seed}"
                    )
                    result = run_training(run_cfg, run_dir=run_dir, log=log)
                    cache[key] = result
                rows.append(_run_row(suite, variant, seed, result, run_cfg))
                matrix = np.asarray(result["test"]["confusion_matrix"], dtype=np.int64)
                confusions[key_variant] = confusions.get(key_variant, 0) + matrix
                histories.setdefault(key_variant, []).append(result["history"])
                # zapis przyrostowy: częściowe wyniki przetrwają przerwanie długiej serii
                save_table_csv(root / "runs.csv", rows)

    save_table_csv(root / "runs.csv", rows)
    summary = _aggregate(rows)
    save_table_csv(root / "summary.csv", summary)

    for suite in suites:
        suite_rows = [row for row in summary if row["suite"] == suite]
        plot_suite_comparison(suite_rows, suite, root / f"comparison_{suite}.png")
        plot_suite_curves(
            {name: histories[(suite, name)] for name in (row["variant"] for row in suite_rows)},
            suite,
            root / f"curves_{suite}.png",
        )
        best = max(suite_rows, key=lambda row: row["test_macro_f1_mean"])
        plot_confusion_matrix(
            confusions[(suite, best["variant"])],
            [str(index) for index in range(NUM_CLASSES)],
            root / f"confusion_{suite}_best.png",
        )

    write_report(
        root / "report.md",
        suites,
        summary,
        cfg,
        root,
        repeats,
        confusions={f"{s}/{v}": m.tolist() for (s, v), m in confusions.items()},
    )
    _print_summary(summary)
    trained = [result for result in cache.values()]
    log(
        f"\nWytrenowano {len(trained)} modeli, ponownie użyto {reused} wyników | "
        f"łączny czas treningu: {format_seconds(sum(r['train_seconds'] for r in trained))}"
    )
    log(f"Raport: {root / 'report.md'}")
    return root
