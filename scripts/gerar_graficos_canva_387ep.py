"""Gera figuras da execução interrompida após 387 épocas para o Canva.

Todas as métricas deste arquivo pertencem à validação, nunca ao teste.
"""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
RESULTADOS = ROOT / "resultados"
FIGURAS = RESULTADOS / "figuras"
AZUL = "#4e82b5"
CIANO = "#58afc1"
ESCURO = "#172735"
LARANJA = "#df8f59"


def linhas_csv(nome: str) -> list[dict[str, str]]:
    with (RESULTADOS / nome).open(encoding="utf-8", newline="") as arquivo:
        return list(csv.DictReader(arquivo))


def preparar_eixos(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e4ebef", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=ESCURO, labelsize=12)


def salvar(fig: plt.Figure, nome: str) -> None:
    FIGURAS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURAS / nome, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def ajustar_para_moldura(nome: str, fonte: str | None = None) -> None:
    """Acrescenta margens brancas para a moldura 1712 × 745 do Canva.

    O Canva usa preenchimento ao substituir imagens. Igualar a proporção evita
    cortar rótulos e números nas bordas do gráfico.
    """
    origem = FIGURAS / nome
    with Image.open(origem) as imagem:
        imagem = imagem.convert("RGB")
        largura, altura = imagem.size
        proporcao = 1712 / 745
        if largura / altura > proporcao:
            nova_largura = largura
            nova_altura = round(largura / proporcao)
        else:
            nova_altura = altura
            nova_largura = round(altura * proporcao)
        tela = Image.new("RGB", (nova_largura, nova_altura), "white")
        tela.paste(imagem, ((nova_largura - largura) // 2, (nova_altura - altura) // 2))
        sufixo = "_moldura_fonte.png" if fonte else "_moldura.png"
        if fonte:
            draw = ImageDraw.Draw(tela)
            font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 24)
            draw.text((65, nova_altura - 35), fonte, fill=ESCURO, font=font)
        tela.save(FIGURAS / nome.replace(".png", sufixo))


def comparacao_epocas() -> None:
    dados = linhas_csv("comparacao_epocas_448_parcial.csv")
    marcos = {12, 60, 150, 250, 387}
    pontos = [r for r in dados if int(r["epocas_consideradas"]) in marcos]
    x = [int(r["epocas_consideradas"]) for r in pontos]
    f1 = [float(r["f1_macro_validacao"]) for r in pontos]
    checkpoint = [int(r["checkpoint_epoca"]) for r in pontos]
    fig, ax = plt.subplots(figsize=(12.4, 4.8))
    ax.plot(x, f1, color=AZUL, marker="o", linewidth=3, markersize=9)
    for epocas, valor, epoca_ckpt in zip(x, f1, checkpoint, strict=True):
        ax.annotate(f"{valor:.1%}\nckpt {epoca_ckpt}", (epocas, valor),
                    xytext=(0, 13), textcoords="offset points", ha="center",
                    fontsize=11, color=ESCURO)
    ax.set_ylim(0.72, 1.015)
    ax.set_xlim(0, 405)
    ax.set_xticks(x)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Épocas concluídas na mesma execução", fontsize=13, color=ESCURO)
    ax.set_ylabel("Melhor F1 macro de validação", fontsize=13, color=ESCURO)
    preparar_eixos(ax)
    fig.tight_layout()
    salvar(fig, "canva_387ep_comparacao_marcos.png")


def primeiras_sessenta() -> None:
    dados = linhas_csv("historicos/CNN-B-128-448ep-parcial.csv")[:60]
    x = list(range(1, len(dados) + 1))
    f1 = [float(r["val_f1_macro"]) for r in dados]
    melhor = [max(f1[:i]) for i in x]
    fig, ax = plt.subplots(figsize=(12.4, 4.8))
    ax.plot(x, f1, color=CIANO, linewidth=1.6, alpha=0.8, label="F1 da época")
    ax.plot(x, melhor, color=AZUL, linewidth=3, label="Melhor F1 até a época")
    ax.scatter([56], [max(f1)], color=LARANJA, s=90, zorder=5)
    ax.annotate("Até 60 épocas: 92,4%\ncheckpoint 56", (56, max(f1)),
                xytext=(-95, -53), textcoords="offset points", fontsize=12,
                color=ESCURO, arrowprops={"arrowstyle": "-", "color": LARANJA})
    ax.set_xlim(1, 60)
    ax.set_ylim(0.55, 1.0)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Época concluída", fontsize=13, color=ESCURO)
    ax.set_ylabel("F1 macro de validação", fontsize=13, color=ESCURO)
    ax.legend(frameon=False, fontsize=11, loc="lower right")
    preparar_eixos(ax)
    fig.tight_layout()
    salvar(fig, "canva_387ep_primeiras_60.png")


def ganho_por_tempo() -> None:
    dados = linhas_csv("comparacao_epocas_448_parcial.csv")
    marcos = {12, 60, 150, 250, 387}
    pontos = [r for r in dados if int(r["epocas_consideradas"]) in marcos]
    minutos = [float(r["tempo_acumulado_s"]) / 60 for r in pontos]
    f1 = [float(r["f1_macro_validacao"]) for r in pontos]
    epocas = [int(r["epocas_consideradas"]) for r in pontos]
    fig, ax = plt.subplots(figsize=(12.4, 4.8))
    ax.plot(minutos, f1, color=AZUL, linewidth=3, marker="o", markersize=9)
    for minuto, valor, epoca in zip(minutos, f1, epocas, strict=True):
        ax.annotate(f"{epoca} épocas\n{valor:.1%}", (minuto, valor),
                    xytext=(0, 12), textcoords="offset points", ha="center",
                    fontsize=11, color=ESCURO)
    ax.set_xlim(0, 87)
    ax.set_ylim(0.72, 1.015)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Tempo acumulado das épocas (minutos)", fontsize=13, color=ESCURO)
    ax.set_ylabel("Melhor F1 macro de validação", fontsize=13, color=ESCURO)
    preparar_eixos(ax)
    fig.tight_layout()
    salvar(fig, "canva_387ep_f1_por_tempo.png")


def metricas_classes() -> None:
    dados = linhas_csv("metricas/CNN-B-128-448ep-parcial_validacao_por_classe.csv")
    nomes = [r["classe"].replace("_", " ") for r in dados]
    valores = [float(r["f1"]) for r in dados]
    fig, ax = plt.subplots(figsize=(12.4, 5.8))
    barras = ax.barh(nomes[::-1], valores[::-1], color=AZUL)
    ax.bar_label(barras, labels=[f"{v:.1%}" for v in valores[::-1]],
                 padding=4, fontsize=10, color=ESCURO)
    ax.set_xlim(0.90, 1.015)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("F1 por classe na validação, checkpoint 372", fontsize=13, color=ESCURO)
    preparar_eixos(ax)
    fig.tight_layout()
    salvar(fig, "canva_387ep_f1_por_classe.png")


def erros_classes() -> None:
    dados = linhas_csv("metricas/CNN-B-128-448ep-parcial_validacao_por_classe.csv")
    pares = [(r["classe"].replace("_", " "), round(int(r["suporte"]) * (1 - float(r["recall"]))))
             for r in dados]
    pares.sort(key=lambda item: item[1], reverse=True)
    nomes, erros = zip(*pares, strict=True)
    assert sum(erros) == 28, "O total deve ser 1049 - 1021 = 28 erros"
    fig, ax = plt.subplots(figsize=(12.4, 5.8))
    barras = ax.barh(nomes[::-1], erros[::-1], color=LARANJA)
    ax.bar_label(barras, labels=[str(v) for v in erros[::-1]],
                 padding=4, fontsize=11, color=ESCURO)
    ax.set_xlim(0, 9.5)
    ax.set_xlabel("Imagens da validação classificadas incorretamente", fontsize=13, color=ESCURO)
    preparar_eixos(ax)
    fig.tight_layout()
    salvar(fig, "canva_387ep_erros_por_classe.png")


if __name__ == "__main__":
    comparacao_epocas()
    primeiras_sessenta()
    ganho_por_tempo()
    metricas_classes()
    erros_classes()
    for nome in (
        "canva_387ep_primeiras_60.png",
        "canva_387ep_f1_por_tempo.png",
        "canva_387ep_f1_por_classe.png",
        "canva_387ep_erros_por_classe.png",
    ):
        if nome == "canva_387ep_primeiras_60.png":
            ajustar_para_moldura(
                nome,
                "Fonte: resultados/historicos/CNN-B-128-448ep-parcial.csv · validação",
            )
        else:
            ajustar_para_moldura(nome)
