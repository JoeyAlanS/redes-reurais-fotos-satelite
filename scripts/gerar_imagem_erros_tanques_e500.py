"""Gera uma prancha com os erros de teste da classe tanques na CNN-B-256 E500."""
from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "resultados/estudos/e500/previsoes/CNN-B-256_teste.csv"
OUTPUT = ROOT / "resultados/estudos/e500/figuras/erros_tanques_cnn_b_256.png"
LABELS = {"storage_tank": "TANQUES", "airport": "AEROPORTO"}
FONT = "/usr/share/fonts/noto/NotoSans-Regular.ttf"
FONT_BOLD = "/usr/share/fonts/noto/NotoSans-Bold.ttf"


def main() -> None:
    with PREDICTIONS.open(encoding="utf-8-sig", newline="") as file:
        rows = [
            row for row in csv.DictReader(file)
            if row["classe_real"] == "storage_tank"
            and row["classe_prevista"] != "storage_tank"
        ]
    if not rows:
        raise SystemExit("Não há erros de classificação para a classe tanques.")

    title_font = ImageFont.truetype(FONT_BOLD, 46)
    subtitle_font = ImageFont.truetype(FONT, 24)
    label_font = ImageFont.truetype(FONT_BOLD, 23)
    body_font = ImageFont.truetype(FONT, 20)
    small_font = ImageFont.truetype(FONT, 17)

    width, card_height, gap = 1800, 310, 20
    top = 260
    height = top + len(rows) * (card_height + gap) + 60
    canvas = Image.new("RGB", (width, height), "#f7fafc")
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((38, 32, width - 38, 152), radius=22, fill="#153047")
    draw.text((72, 54), "ERROS EM CENAS DE TANQUES · CNN-B-256", font=title_font, fill="white")
    draw.text((72, 174), f"Os {len(rows)} erros de teste desta classe foram previstos como:", font=subtitle_font, fill="#263f54")
    draw.text((72, 210), "A confiança softmax é a pontuação da previsão, não uma probabilidade calibrada.", font=body_font, fill="#53697b")

    for index, row in enumerate(rows, 1):
        y = top + (index - 1) * (card_height + gap)
        draw.rounded_rectangle((45, y, width - 45, y + card_height), radius=18,
                               fill="white", outline="#d4e0e7", width=2)
        source = Image.open(ROOT / row["arquivo"]).convert("RGB")
        source.thumbnail((270, 270), Image.Resampling.LANCZOS)
        x_image, y_image = 75, y + 20 + (270 - source.height) // 2
        canvas.paste(source, (x_image, y_image))
        draw.rounded_rectangle((65, y + 10, 355, y + 300), radius=8,
                               outline="#c6d7e1", width=2)

        actual = LABELS.get(row["classe_real"], row["classe_real"].upper())
        predicted = LABELS.get(row["classe_prevista"], row["classe_prevista"].upper())
        draw.text((400, y + 50), f"EXEMPLO {index}", font=label_font, fill="#647d8e")
        draw.text((400, y + 94), "CLASSE REAL", font=small_font, fill="#53697b")
        draw.text((400, y + 124), actual, font=label_font, fill="#0b777d")
        draw.text((730, y + 94), "PREVISTA COMO", font=small_font, fill="#53697b")
        draw.text((730, y + 124), predicted, font=label_font, fill="#a44c37")
        confidence = float(row["confianca"]) * 100
        draw.text((400, y + 205), f"Pontuação softmax: {confidence:.2f}%", font=body_font, fill="#263f54")
        draw.text((400, y + 245), Path(row["arquivo"]).name, font=small_font, fill="#647d8e")
        draw.text((1450, y + 260), f"{index}/{len(rows)}", font=body_font, fill="#647d8e")

    draw.text((48, height - 43),
              "E500 · teste · imagens originais da partição de teste · resultado desta execução.",
              font=body_font, fill="#647d8e")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUTPUT, optimize=True)
    print(OUTPUT)


if __name__ == "__main__":
    main()
