"""
Evaluación comparativa v1 (Baseline: solo MiniLM + coseno >= 0.68)
vs v2 (Propuesto: Pipeline híbrido MiniLM + mDeBERTa NLI + BETO + estilo).

Genera en evaluacion/resultados/:
  - reporte_benchmark.json
  - reporte_benchmark.txt
  - matriz_confusion_comparativa.png (300 dpi)
  - comparativa_metricas_v1_v2.png   (300 dpi)
  - rendimiento_por_categoria.png    (300 dpi)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# Permitir importar el paquete `app` al ejecutar desde cualquier directorio
EVAL_DIR = Path(__file__).resolve().parent
BASE_DIR = EVAL_DIR.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.config import (
    CLASE_CONGRUENTE,
    CLASE_CONTRADICTORIO,
    CLASES_ORDENADAS,
    TOP_K_ORACIONES,
    UMBRAL_BASELINE_V1,
)
from app.extractor import limpiar_y_segmentar
from app.nlp_engine import NLPEngine

DATASET_PATH = EVAL_DIR / "dataset_evaluacion.json"
RESULTADOS_DIR = EVAL_DIR / "resultados"


def evaluar_v1_baseline(engine: NLPEngine, titular: str, cuerpo: str) -> Dict[str, object]:
    """Lógica exacta de la v1: solo MiniLM + similitud del coseno con umbral 0.68."""
    t0 = time.perf_counter()
    prep = limpiar_y_segmentar(cuerpo_raw=cuerpo, titular_original=titular)
    titular_limpio = str(prep["titular_limpio"]) or str(prep["titular_original"])
    oraciones = list(prep["oraciones"])

    _, sim_max = engine.recuperar_top_oraciones(
        titular_limpio=titular_limpio,
        oraciones=oraciones,
        top_k=TOP_K_ORACIONES,
    )
    pred_binaria = 0 if sim_max >= UMBRAL_BASELINE_V1 else 1
    lat_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "pred_binaria": pred_binaria,
        "similitud_max": sim_max,
        "latencia_ms": lat_ms,
    }


def calcular_metricas_binarias(y_true: List[int], y_pred: List[int], latencias: List[float]) -> Dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_binario": round(float(f1_score(y_true, y_pred, average="binary", zero_division=0)), 4),
        "latencia_media_ms": round(float(np.mean(latencias)), 2),
    }


def generar_graficos(
    y_true_bin: List[int],
    y_pred_v1_bin: List[int],
    y_pred_v2_bin: List[int],
    metricas_v1: Dict[str, float],
    metricas_v2: Dict[str, float],
    acierto_cat_v1: Dict[str, float],
    acierto_cat_v2: Dict[str, float],
) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    etiquetas_bin = ["Congruente (0)", "Incongruente (1)"]

    # 1. Matriz de confusión comparativa (v1 vs v2)
    cm_v1 = confusion_matrix(y_true_bin, y_pred_v1_bin, labels=[0, 1])
    cm_v2 = confusion_matrix(y_true_bin, y_pred_v2_bin, labels=[0, 1])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    sns.heatmap(
        cm_v1, annot=True, fmt="d", cmap="Oranges", cbar=False,
        xticklabels=etiquetas_bin, yticklabels=etiquetas_bin, ax=axes[0],
        annot_kws={"size": 14, "weight": "bold"},
    )
    axes[0].set_title(f"Modelo v1 (Baseline Coseno ≥ {UMBRAL_BASELINE_V1})", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Predicción")
    axes[0].set_ylabel("Etiqueta Real")

    sns.heatmap(
        cm_v2, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=etiquetas_bin, yticklabels=etiquetas_bin, ax=axes[1],
        annot_kws={"size": 14, "weight": "bold"},
    )
    axes[1].set_title("Modelo v2 (Híbrido MiniLM + mDeBERTa NLI + BETO)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Predicción")
    axes[1].set_ylabel("Etiqueta Real")

    plt.suptitle("Matriz de Confusión Comparativa (n = 100 noticias)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(RESULTADOS_DIR / "matriz_confusion_comparativa.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Comparativa de métricas v1 vs v2
    nombres = ["Accuracy", "Precision", "Recall", "F1-Macro"]
    vals_v1 = [
        metricas_v1["accuracy"] * 100,
        metricas_v1["precision"] * 100,
        metricas_v1["recall"] * 100,
        metricas_v1["f1_macro"] * 100,
    ]
    vals_v2 = [
        metricas_v2["accuracy"] * 100,
        metricas_v2["precision"] * 100,
        metricas_v2["recall"] * 100,
        metricas_v2["f1_macro"] * 100,
    ]

    x = np.arange(len(nombres))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    b1 = ax.bar(x - width / 2, vals_v1, width, label="v1 (Solo Coseno)", color="#f59e0b")
    b2 = ax.bar(x + width / 2, vals_v2, width, label="v2 (Híbrido NLI)", color="#0284c7")

    ax.set_ylabel("Porcentaje (%)")
    ax.set_title("Comparativa Global de Métricas: v1 vs v2", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(nombres, fontsize=11)
    ax.set_ylim(0, 112)
    ax.legend(loc="upper left")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center", va="bottom", fontsize=9.5, fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(RESULTADOS_DIR / "comparativa_metricas_v1_v2.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. Rendimiento por categoría (4 clases)
    cats = CLASES_ORDENADAS
    r_v1 = [acierto_cat_v1[c] * 100 for c in cats]
    r_v2 = [acierto_cat_v2[c] * 100 for c in cats]

    x = np.arange(len(cats))
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    b1 = ax.bar(x - width / 2, r_v1, width, label="v1 (Solo Coseno)", color="#f59e0b")
    b2 = ax.bar(x + width / 2, r_v2, width, label="v2 (Híbrido NLI)", color="#10b981")

    ax.set_ylabel("Tasa de Acierto Binario (%)")
    ax.set_title("Rendimiento por Categoría de Noticia: v1 vs v2 (25 casos por clase)", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=10)
    ax.set_ylim(0, 112)
    ax.legend(loc="upper right")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.0f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center", va="bottom", fontsize=9.5, fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(RESULTADOS_DIR / "rendimiento_por_categoria.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def ejecutar_benchmark() -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"No se encontró el dataset en {DATASET_PATH}")

    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
    with DATASET_PATH.open("r", encoding="utf-8") as f:
        dataset: List[Dict[str, object]] = json.load(f)

    print(f"Cargando dataset con {len(dataset)} noticias...")
    engine = NLPEngine.get_instance()
    engine.cargar_modelos()

    y_true_bin: List[int] = []
    y_true_multi: List[str] = []
    y_pred_v1_bin: List[int] = []
    y_pred_v2_bin: List[int] = []
    y_pred_v2_multi: List[str] = []
    latencias_v1: List[float] = []
    latencias_v2: List[float] = []
    detalle_errores_v2: List[Dict[str, object]] = []

    for i, item in enumerate(dataset, start=1):
        titular = str(item["titular"])
        cuerpo = str(item["cuerpo"])
        et_real = str(item["etiqueta_real"])
        et_bin = int(item["etiqueta_binaria"])

        y_true_bin.append(et_bin)
        y_true_multi.append(et_real)

        # Evaluar v1
        res_v1 = evaluar_v1_baseline(engine, titular, cuerpo)
        y_pred_v1_bin.append(int(res_v1["pred_binaria"]))
        latencias_v1.append(float(res_v1["latencia_ms"]))

        # Evaluar v2 (sin XAI en benchmark masivo para medir latencia del clasificador)
        res_v2 = engine.analizar(titular=titular, cuerpo=cuerpo, activar_xai=False)
        pred_multi_v2 = str(res_v2["etiqueta"])
        pred_bin_v2 = 0 if pred_multi_v2 == CLASE_CONGRUENTE else 1
        y_pred_v2_multi.append(pred_multi_v2)
        y_pred_v2_bin.append(pred_bin_v2)
        latencias_v2.append(float(res_v2["latencia_ms"]))

        if pred_multi_v2 != et_real:
            detalle_errores_v2.append({
                "id": item["id"],
                "real": et_real,
                "pred_v2": pred_multi_v2,
                "sim": res_v2["similitud_max"],
                "nli": res_v2["nli"],
                "cb_score": res_v2["rasgos_clickbait"]["score"],
                "titular": titular,
            })

        if i % 20 == 0 or i == len(dataset):
            print(f"  Procesados {i}/{len(dataset)} casos...")

    metricas_v1 = calcular_metricas_binarias(y_true_bin, y_pred_v1_bin, latencias_v1)
    metricas_v2 = calcular_metricas_binarias(y_true_bin, y_pred_v2_bin, latencias_v2)

    # Métricas multiclase para v2
    acc_multi_v2 = round(float(accuracy_score(y_true_multi, y_pred_v2_multi)), 4)
    f1_multi_v2 = round(float(f1_score(y_true_multi, y_pred_v2_multi, average="macro", zero_division=0)), 4)
    reporte_multi_txt = classification_report(
        y_true_multi, y_pred_v2_multi, labels=CLASES_ORDENADAS, digits=4, zero_division=0
    )

    # Rendimiento binario por cada una de las 4 categorías
    acierto_cat_v1: Dict[str, float] = {}
    acierto_cat_v2: Dict[str, float] = {}
    acierto_cat_v2_exacto: Dict[str, float] = {}
    for cat in CLASES_ORDENADAS:
        idxs = [idx for idx, label in enumerate(y_true_multi) if label == cat]
        acierto_cat_v1[cat] = round(
            float(np.mean([y_pred_v1_bin[j] == y_true_bin[j] for j in idxs])), 4
        )
        acierto_cat_v2[cat] = round(
            float(np.mean([y_pred_v2_bin[j] == y_true_bin[j] for j in idxs])), 4
        )
        acierto_cat_v2_exacto[cat] = round(
            float(np.mean([y_pred_v2_multi[j] == y_true_multi[j] for j in idxs])), 4
        )

    # Análisis específico de los 25 casos Contradictorios (Adversarios)
    idxs_contra = [idx for idx, label in enumerate(y_true_multi) if label == CLASE_CONTRADICTORIO]
    aciertos_contra_v1 = sum(1 for j in idxs_contra if y_pred_v1_bin[j] == 1)
    aciertos_contra_v2_bin = sum(1 for j in idxs_contra if y_pred_v2_bin[j] == 1)
    aciertos_contra_v2_exacto = sum(1 for j in idxs_contra if y_pred_v2_multi[j] == CLASE_CONTRADICTORIO)

    generar_graficos(
        y_true_bin=y_true_bin,
        y_pred_v1_bin=y_pred_v1_bin,
        y_pred_v2_bin=y_pred_v2_bin,
        metricas_v1=metricas_v1,
        metricas_v2=metricas_v2,
        acierto_cat_v1=acierto_cat_v1,
        acierto_cat_v2=acierto_cat_v2,
    )

    resumen = {
        "total_casos": len(dataset),
        "binario_v1": metricas_v1,
        "binario_v2": metricas_v2,
        "multiclase_v2": {
            "accuracy": acc_multi_v2,
            "f1_macro": f1_multi_v2,
            "acierto_exacto_por_clase": acierto_cat_v2_exacto,
        },
        "rendimiento_binario_por_categoria": {
            "v1": acierto_cat_v1,
            "v2": acierto_cat_v2,
        },
        "analisis_adversarios_contradictorios": {
            "total": len(idxs_contra),
            "detectados_v1_binario": aciertos_contra_v1,
            "tasa_v1_pct": round(aciertos_contra_v1 / max(1, len(idxs_contra)) * 100.0, 2),
            "detectados_v2_binario": aciertos_contra_v2_bin,
            "tasa_v2_binario_pct": round(aciertos_contra_v2_bin / max(1, len(idxs_contra)) * 100.0, 2),
            "clasificados_v2_contradictorio_exacto": aciertos_contra_v2_exacto,
            "tasa_v2_exacto_pct": round(aciertos_contra_v2_exacto / max(1, len(idxs_contra)) * 100.0, 2),
        },
        "errores_multiclase_v2_count": len(detalle_errores_v2),
        "errores_multiclase_v2": detalle_errores_v2,
    }

    with (RESULTADOS_DIR / "reporte_benchmark.json").open("w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2)

    lineas = [
        "=" * 78,
        "BENCHMARK COMPARATIVO: DETECTOR DE INCONGRUENCIAS Y CLICKBAIT (v1 vs v2)",
        "=" * 78,
        f"Dataset evaluado: {len(dataset)} noticias (25 por clase)",
        "",
        "1. TABLA COMPARATIVA BINARIA (Congruente = 0 vs Incongruente/Alerta = 1)",
        f"{'Métrica':<22} | {'v1 (Solo Coseno)':>18} | {'v2 (Híbrido NLI)':>18}",
        "-" * 65,
        f"{'Accuracy':<22} | {metricas_v1['accuracy']*100:>17.2f}% | {metricas_v2['accuracy']*100:>17.2f}%",
        f"{'Precision':<22} | {metricas_v1['precision']*100:>17.2f}% | {metricas_v2['precision']*100:>17.2f}%",
        f"{'Recall':<22} | {metricas_v1['recall']*100:>17.2f}% | {metricas_v2['recall']*100:>17.2f}%",
        f"{'F1-Macro':<22} | {metricas_v1['f1_macro']*100:>17.2f}% | {metricas_v2['f1_macro']*100:>17.2f}%",
        f"{'Latencia media (ms)':<22} | {metricas_v1['latencia_media_ms']:>15.2f} ms | {metricas_v2['latencia_media_ms']:>15.2f} ms",
        "",
        "2. RENDIMIENTO BINARIO POR CATEGORÍA (Tasa de Acierto)",
        f"{'Categoría':<24} | {'v1 (Coseno)':>14} | {'v2 (Binario)':>14} | {'v2 (4 Clases)':>14}",
        "-" * 75,
    ]
    for cat in CLASES_ORDENADAS:
        lineas.append(
            f"{cat:<24} | {acierto_cat_v1[cat]*100:>13.1f}% | {acierto_cat_v2[cat]*100:>13.1f}% | {acierto_cat_v2_exacto[cat]*100:>13.1f}%"
        )

    adv = resumen["analisis_adversarios_contradictorios"]
    lineas.extend([
        "",
        "3. ANÁLISIS DE CASOS ADVERSARIOS (25 CONTRADICTORIOS)",
        f"  - v1 (Solo Coseno >= {UMBRAL_BASELINE_V1}): detectó {adv['detectados_v1_binario']}/{adv['total']} ({adv['tasa_v1_pct']:.1f}%)",
        f"  - v2 (Híbrido NLI - Binario): detectó {adv['detectados_v2_binario']}/{adv['total']} ({adv['tasa_v2_binario_pct']:.1f}%)",
        f"  - v2 (Híbrido NLI - Clase exacta 'Contradictorio'): {adv['clasificados_v2_contradictorio_exacto']}/{adv['total']} ({adv['tasa_v2_exacto_pct']:.1f}%)",
        "",
        "4. REPORTE MULTICLASE v2 (4 CLASES)",
        f"  - Accuracy Multiclase v2: {acc_multi_v2*100:.2f}%",
        f"  - F1-Macro Multiclase v2: {f1_multi_v2*100:.2f}%",
        "",
        reporte_multi_txt,
        f"Gráficos PNG (300 dpi) guardados en: {RESULTADOS_DIR}",
    ])

    texto_reporte = "\n".join(lineas)
    with (RESULTADOS_DIR / "reporte_benchmark.txt").open("w", encoding="utf-8") as f:
        f.write(texto_reporte)

    print("\n" + texto_reporte)


if __name__ == "__main__":
    ejecutar_benchmark()
