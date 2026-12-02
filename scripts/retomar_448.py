"""Continua a CNN-B-128 a partir do melhor checkpoint da tentativa de 448 épocas.

A tentativa anterior salvou apenas os pesos da época 372, sem estado do Adam.
Esta é uma ramificação do treino: refaz as épocas 373–387 e segue até 448.
O histórico e o checkpoint originais ficam intactos; o teste não é usado.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from projeto3.dataset import load_partition, make_dataset  # noqa: E402
from projeto3.models import build_model  # noqa: E402
from treinar import SelecaoF1Macro, hardware  # noqa: E402

NAME = "CNN-B-128-448ep-retomada"
PARENT = "CNN-B-128-448ep-parcial"
SOURCE_EPOCH = 372
SEED = 42
LEARNING_RATE = 1e-3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limite", type=int, default=448)
    args = parser.parse_args()
    if args.limite <= SOURCE_EPOCH:
        raise ValueError("O limite deve ser maior que a época do checkpoint de origem")

    load_dotenv(ROOT / ".env")
    batch = int(os.getenv("BATCH_SIZE_128", 8))
    augmentation = os.getenv("AUGMENTATION", "1") == "1"
    if batch != 8 or not augmentation:
        raise ValueError("Esta comparação exige lote 8 e AUGMENTATION=1")

    source = ROOT / "modelos" / f"{PARENT}.keras"
    source_meta = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
    if source_meta["checkpoint_epoca"] != SOURCE_EPOCH or source_meta["epocas_concluidas"] != 387:
        raise ValueError("O checkpoint de origem não corresponde à tentativa documentada")
    if not source.is_file():
        raise FileNotFoundError(source)

    target = ROOT / "modelos" / f"{NAME}.keras"
    latest = ROOT / "modelos" / f"{NAME}-ultimo.keras"
    history = ROOT / "resultados" / "historicos" / f"{NAME}.csv"
    if target.exists() or latest.exists() or history.exists():
        raise FileExistsError("A retomada já tem saídas; preserve os resultados existentes")

    tf.keras.utils.set_random_seed(SEED)
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    train = make_dataset(ROOT, "treino", 128, batch, augmentation=augmentation)
    validation = make_dataset(ROOT, "validacao", 128, batch)
    train_files, _ = load_partition(ROOT, "treino")
    validation_files, labels = load_partition(ROOT, "validacao")

    # O arquivo de inferência não inclui otimizador: Adam recomeça neste segmento.
    model = tf.keras.models.load_model(source, compile=False)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    selector = SelecaoF1Macro(validation, labels, target, build_model("CNN", "B", 128),
                              patience=4, stop_early=False)
    selector.best_f1 = float(source_meta["f1_macro_validacao_checkpoint"])
    selector.best_epoch = SOURCE_EPOCH

    history.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    model.fit(train, validation_data=validation, initial_epoch=SOURCE_EPOCH, epochs=args.limite,
              verbose=2, callbacks=[selector, tf.keras.callbacks.CSVLogger(history),
                                    tf.keras.callbacks.ModelCheckpoint(latest, save_freq="epoch")])
    elapsed = time.perf_counter() - started
    # CSVLogger usa CRLF; padroniza o artefato versionado com LF.
    history.write_bytes(history.read_bytes().replace(b"\r\n", b"\n"))

    selected = target if target.exists() else source
    saved = tf.keras.models.load_model(selected, compile=False)
    predicted = np.argmax(saved.predict(validation, verbose=0), axis=1)
    f1_saved = float(f1_score(labels, predicted, average="macro", zero_division=0))
    if abs(f1_saved - selector.best_f1) > 1e-6:
        raise RuntimeError("O checkpoint escolhido não reproduziu o F1 esperado")

    metadata = {
        "experimento": NAME,
        "status": "concluido",
        "tipo": "ramificacao_do_checkpoint_372; nao_e_continuacao_exata_da_epoca_387",
        "origem": str(source.relative_to(ROOT)),
        "origem_epoca": SOURCE_EPOCH,
        "epocas_anteriores_concluidas": source_meta["epocas_concluidas"],
        "epocas_refeitas": list(range(SOURCE_EPOCH + 1, source_meta["epocas_concluidas"] + 1)),
        "epocas_novas_executadas": len(selector.epoch_times),
        "limite_epocas": args.limite,
        "checkpoint_epoca": selector.best_epoch,
        "checkpoint_arquivo": str(selected.relative_to(ROOT)),
        "f1_macro_validacao_checkpoint": f1_saved,
        "acuracia_validacao_checkpoint": float(accuracy_score(labels, predicted)),
        "f1_macro_validacao_origem": float(source_meta["f1_macro_validacao_checkpoint"]),
        "otimizador": "Adam",
        "estado_otimizador_reiniciado": True,
        "taxa_aprendizagem": LEARNING_RATE,
        "funcao_perda": "sparse_categorical_crossentropy",
        "lote": batch,
        "semente": SEED,
        "aumento": "espelhamento horizontal/vertical e rotação de 90° aleatórios (só treino)",
        "imagens_treino": len(train_files),
        "imagens_validacao": len(validation_files),
        "parada_antecipada_ativa": False,
        "criterio_checkpoint": "maior F1 macro de validação, incluindo o checkpoint de origem",
        "tempo_segmento_segundos": elapsed,
        "tempo_medio_epoca_segundos": float(np.mean(selector.epoch_times)),
        "hardware": hardware(),
        "data": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    target.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
