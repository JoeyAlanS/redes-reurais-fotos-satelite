"""Mostra separadamente a tentativa interrompida e a ramificação do checkpoint 372."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "resultados" / "historicos"


def read(name: str) -> list[dict]:
    with (HISTORY / f"{name}.csv").open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main() -> None:
    original = read("CNN-B-128-448ep-parcial")
    branch = read("CNN-B-128-448ep-retomada")
    meta = json.loads((ROOT / "modelos/CNN-B-128-448ep-retomada.json").read_text(encoding="utf-8"))
    if (len(original), len(branch), int(branch[0]["epoch"]), int(branch[-1]["epoch"])) != (387, 76, 372, 447):
        raise ValueError("Os históricos não correspondem às épocas documentadas")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, metric, title in zip(axes, ("val_f1_macro", "val_loss"),
                                  ("F1 macro de validação", "Perda de validação")):
        for rows, color, label in ((original, "#155e75", "execução original (1–387)"),
                                   (branch, "#d97706", "retomada da 372 (373–448)")):
            ax.plot([int(row["epoch"]) + 1 for row in rows],
                    [float(row[metric]) for row in rows], color=color,
                    lw=1.3, alpha=0.85, label=label)
        ax.axvline(372, color="#15803d", ls=":", lw=1.2, label="checkpoint de origem (372)")
        ax.set(title=title, xlabel="Época", ylabel=metric.replace("val_", ""))
        ax.set_xlim(300, 448)
        ax.grid(alpha=0.25)
    axes[0].scatter(372, meta["f1_macro_validacao_checkpoint"], color="#15803d", zorder=4)
    best_branch = max(branch, key=lambda row: float(row["val_f1_macro"]))
    axes[0].scatter(int(best_branch["epoch"]) + 1, float(best_branch["val_f1_macro"]),
                    color="#d97706", marker="D", s=35, zorder=4,
                    label=f"melhor da retomada ({int(best_branch['epoch']) + 1})")
    axes[0].set_ylim(0.92, 0.99)
    axes[1].set_ylim(0.15, 0.45)
    axes[0].legend(fontsize=8, loc="lower left")
    fig.text(0.01, 0.01,
             "A retomada reiniciou Adam e refaz as épocas 373–387. Linhas sobrepostas são execuções diferentes; somente validação.",
             fontsize=8, color="0.35")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    output = ROOT / "resultados/figuras/comparacao_retomada_448.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
