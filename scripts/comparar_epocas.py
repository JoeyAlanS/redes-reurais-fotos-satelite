"""Compara os limites de 12, 24 e 60 épocas sem usar o conjunto de teste."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HISTORICOS = ROOT / "resultados" / "historicos"
MODELOS = ROOT / "modelos"


def ler_historico(nome: str) -> list[dict]:
    with (HISTORICOS / f"{nome}.csv").open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def ler_metadata(nome: str) -> dict:
    return json.loads((MODELOS / f"{nome}.json").read_text(encoding="utf-8"))


def linha(nome: str, historico: list[dict], limite: int, origem: str) -> dict:
    janela = historico[:limite]
    melhor = max(janela, key=lambda item: float(item["val_f1_macro"]))
    return {
        "cenario": nome,
        "origem": origem,
        "limite_epocas": limite,
        "epocas_consideradas": len(janela),
        "checkpoint_epoca": int(melhor["epoch"]) + 1,
        "f1_macro_validacao": round(float(melhor["val_f1_macro"]), 6),
        "acuracia_validacao": round(float(melhor["val_accuracy"]), 6),
        "perda_validacao": round(float(melhor["val_loss"]), 6),
        "tempo_acumulado_s": round(sum(float(row["tempo_epoca_s"]) for row in janela), 1),
    }


def main() -> None:
    original = ler_historico("CNN-B-128")
    repeticao_24 = ler_historico("CNN-B-128-24ep")
    completo = ler_historico("CNN-B-128-60ep")
    meta = ler_metadata("CNN-B-128-60ep")
    if len(completo) != 60 or meta["checkpoint_epoca"] != max(
        range(1, 61), key=lambda epoch: float(completo[epoch - 1]["val_f1_macro"])
    ):
        raise ValueError("O histórico de 60 épocas não corresponde ao checkpoint")

    resumo = [
        linha("treino_original_12", original, 12, "execucao_independente"),
        linha("treino_24_com_parada", repeticao_24, 24, "execucao_independente"),
        *(linha(f"mesma_execucao_60_ate_{limite}", completo, limite, "mesma_execucao_60")
          for limite in (12, 24, 60)),
    ]
    destino = ROOT / "resultados" / "comparacao_epocas.csv"
    with destino.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=resumo[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(resumo)

    epocas = [int(row["epoch"]) + 1 for row in completo]
    f1 = [float(row["val_f1_macro"]) for row in completo]
    treino = [float(row["loss"]) for row in completo]
    validacao = [float(row["val_loss"]) for row in completo]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(epocas, f1, color="#155e75", lw=1.7, label="F1 macro de validação")
    cores = {12: "#d97706", 24: "#7c3aed", 60: "#15803d"}
    for item in resumo[-3:]:
        limite = item["limite_epocas"]
        epoca = item["checkpoint_epoca"]
        valor = item["f1_macro_validacao"]
        axes[0].axvline(limite, color=cores[limite], ls=":", lw=1, alpha=0.8)
        axes[0].scatter(epoca, valor, color=cores[limite], s=55, zorder=3,
                        label=f"até {limite}: melhor época {epoca} ({valor:.1%})")
    axes[0].set_title("Uma execução: melhor F1 até cada limite")
    axes[0].set_ylabel("F1 macro")
    axes[0].set_xlabel("Época")
    axes[0].set_ylim(0.4, 1.0)
    axes[0].legend(fontsize=8, loc="lower right")
    axes[1].plot(epocas, treino, label="perda de treino", color="#155e75")
    axes[1].plot(epocas, validacao, label="perda de validação", color="#d97706")
    axes[1].axvline(meta["checkpoint_epoca"], color="#15803d", ls=":", lw=1.2,
                    label=f"checkpoint: época {meta['checkpoint_epoca']}")
    axes[1].set_title("Perda durante as 60 épocas")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Entropia cruzada")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.set_xlim(1, 60)
    fig.text(0.01, 0.01, "Fonte: resultados/historicos/CNN-B-128-60ep.csv; somente validação.",
             fontsize=8, color="0.35")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    figura = ROOT / "resultados" / "figuras" / "comparacao_epocas_CNN-B-128.png"
    fig.savefig(figura, dpi=170)
    plt.close(fig)
    print(destino)
    print(figura)

    estudo_parcial()


def estudo_parcial() -> None:
    """Registra apenas as épocas concluídas da tentativa de limite 448."""
    nome = "CNN-B-128-448ep-parcial"
    if not (HISTORICOS / f"{nome}.csv").is_file():
        return
    historico = ler_historico(nome)
    meta = ler_metadata(nome)
    if meta["status"] != "interrompido_pelo_usuario" or len(historico) != meta["epocas_concluidas"]:
        raise ValueError("O estudo parcial não corresponde aos metadados")
    limites = (12, 24, 60, 100, 150, 200, 250, 300, 350, len(historico))
    resumo = [linha(f"mesma_execucao_ate_{limite}", historico, limite,
                    "tentativa_limite_448_interrompida") for limite in limites]
    destino = ROOT / "resultados" / "comparacao_epocas_448_parcial.csv"
    with destino.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=resumo[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(resumo)

    epocas = [int(row["epoch"]) + 1 for row in historico]
    f1 = [float(row["val_f1_macro"]) for row in historico]
    treino = [float(row["loss"]) for row in historico]
    validacao = [float(row["val_loss"]) for row in historico]
    melhor_ate = []
    atual = -1.0
    for valor in f1:
        atual = max(atual, valor)
        melhor_ate.append(atual)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(epocas, f1, color="#155e75", lw=1, alpha=0.5, label="F1 da época")
    axes[0].plot(epocas, melhor_ate, color="#15803d", lw=2,
                 label="melhor F1 até a época")
    for limite, cor in ((60, "#d97706"), (200, "#7c3aed"), (len(historico), "#b91c1c")):
        item = next(row for row in resumo if row["limite_epocas"] == limite)
        axes[0].scatter(item["checkpoint_epoca"], item["f1_macro_validacao"],
                        color=cor, s=45, zorder=4,
                        label=f"até {limite}: {item['f1_macro_validacao']:.1%}")
    axes[0].set_title("F1 macro na validação")
    axes[0].set_ylabel("F1 macro")
    axes[0].set_ylim(0.4, 1.01)
    axes[0].legend(fontsize=8, loc="lower right")
    axes[1].plot(epocas, treino, color="#155e75", lw=1.3, label="perda de treino")
    axes[1].plot(epocas, validacao, color="#d97706", lw=1.1,
                 label="perda de validação")
    axes[1].axvline(meta["checkpoint_epoca"], color="#15803d", ls=":",
                    label=f"checkpoint: época {meta['checkpoint_epoca']}")
    axes[1].set_title("Perda por época")
    axes[1].set_ylabel("Entropia cruzada")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel("Época concluída")
        ax.set_xlim(1, len(historico))
        ax.grid(alpha=0.25)
    fig.text(0.01, 0.01,
             f"Limite solicitado: 448; interrompido após {len(historico)} épocas. Somente validação.",
             fontsize=8, color="0.35")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    figura = ROOT / "resultados" / "figuras" / "comparacao_epocas_448_parcial.png"
    fig.savefig(figura, dpi=170)
    plt.close(fig)
    print(destino)
    print(figura)


if __name__ == "__main__":
    main()
