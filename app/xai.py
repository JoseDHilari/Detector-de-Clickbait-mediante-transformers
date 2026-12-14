"""
Módulo de Explicabilidad (XAI) y Detector de Rasgos Estilísticos de Clickbait.
- Analiza señales estilísticas en el titular (signos ¡!/¿?, MAYÚSCULAS, palabras gancho).
- Realiza oclusión léxica (Leave-One-Out) sobre las palabras significativas del titular
  consultando el evaluador NLI para generar un mapa de calor normalizado [-1, 1].
"""

from __future__ import annotations

import re
from typing import Callable, Dict, List, Tuple

from app.config import PATRONES_CLICKBAIT_COMPILADOS, STOPWORDS_XAI

_RE_PALABRA = re.compile(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9]+")


def analizar_rasgos_clickbait(titular: str) -> Dict[str, object]:
    """
    Calcula un score de clickbait estilístico en [0.0, 1.0] y devuelve
    la lista de señales detectadas en el titular.
    """
    titular = (titular or "").strip()
    if not titular:
        return {"score": 0.0, "senales": []}

    score = 0.0
    senales: List[str] = []

    # 1. Signos de exclamación e interrogación
    exclamaciones = titular.count("!") + titular.count("¡")
    interrogaciones = titular.count("?") + titular.count("¿")
    if exclamaciones >= 1:
        aporte = min(0.30, 0.15 + 0.05 * max(0, exclamaciones - 1))
        score += aporte
        senales.append(f"Uso de signos de exclamación ({exclamaciones})")
    if interrogaciones >= 1:
        aporte = min(0.20, 0.12 + 0.04 * max(0, interrogaciones - 1))
        score += aporte
        senales.append(f"Titular en forma de pregunta gancho ({interrogaciones})")

    # 2. Proporción de palabras en MAYÚSCULAS (excluyendo siglas cortas <= 3 letras)
    palabras = _RE_PALABRA.findall(titular)
    palabras_largas = [p for p in palabras if len(p) >= 4 and any(c.isalpha() for c in p)]
    palabras_mayus = [p for p in palabras_largas if p.isupper()]
    if palabras_largas and palabras_mayus:
        ratio_mayus = len(palabras_mayus) / len(palabras_largas)
        if len(palabras_mayus) >= 1 and ratio_mayus >= 0.15:
            aporte = min(0.35, 0.15 + ratio_mayus * 0.30)
            score += aporte
            senales.append(
                f"Énfasis en MAYÚSCULAS ({len(palabras_mayus)} palabra(s): {', '.join(palabras_mayus[:4])})"
            )

    # 3. Palabras y frases gancho de clickbait
    coincidencias: List[str] = []
    for _, regex in PATRONES_CLICKBAIT_COMPILADOS:
        match = regex.search(titular)
        if match:
            coincidencias.append(match.group(0).strip())

    if coincidencias:
        # Eliminar duplicados manteniendo orden
        unicas = list(dict.fromkeys(c.lower() for c in coincidencias))
        aporte = min(0.65, 0.28 * len(unicas))
        score += aporte
        senales.append(f"Palabras gancho detectadas: {', '.join(unicas[:5])}")

    # 4. Puntos suspensivos de intriga
    if "..." in titular or "…" in titular:
        score += 0.12
        senales.append("Uso de puntos suspensivos de intriga (...)")

    score_final = round(min(1.0, score), 4)
    return {
        "score": score_final,
        "senales": senales,
    }


def _score_incongruencia_nli(probs: Dict[str, float]) -> float:
    """
    Índice continuo de incongruencia en [-1, 1] basado en NLI:
    +1 = contradicción total, -1 = implicación total.
    """
    return float(probs.get("contradiction", 0.0) - probs.get("entailment", 0.0))


def calcular_mapa_calor_xai(
    titular: str,
    oracion_evidencia: str,
    evaluar_nli_fn: Callable[[List[Tuple[str, str]]], List[Dict[str, float]]],
    probs_base: Dict[str, float] | None = None,
) -> List[Dict[str, object]]:
    """
    Explicabilidad por Oclusión Léxica (Leave-One-Out):
    Oculta una palabra significativa a la vez en el titular y mide el cambio (delta)
    en el score de incongruencia NLI respecto al titular completo.

    Convención de signo del peso normalizado en [-1, 1]:
    - Peso > 0 (rojo en frontend): la palabra incrementa la contradicción / alerta.
    - Peso < 0 (verde en frontend): la palabra refuerza la alineación / implicación.
    - Peso == 0 (neutro): stopword o sin impacto relevante.
    """
    titular = (titular or "").strip()
    if not titular or not oracion_evidencia:
        return []

    tokens = titular.split()
    if len(tokens) <= 1:
        return [{"palabra": t, "peso": 0.0} for t in tokens]

    if probs_base is None:
        probs_base = evaluar_nli_fn([(oracion_evidencia, titular)])[0]
    base_incongruencia = _score_incongruencia_nli(probs_base)

    # Identificar índices de tokens significativos (no stopwords cortas)
    indices_evaluar: List[int] = []
    pares_ocluidos: List[Tuple[str, str]] = []

    for idx, token in enumerate(tokens):
        limpio = _RE_PALABRA.findall(token)
        palabra_norm = "".join(limpio).lower()
        if not palabra_norm or palabra_norm in STOPWORDS_XAI or len(palabra_norm) <= 2:
            continue
        titular_ocluido = " ".join(tokens[:idx] + tokens[idx + 1 :]).strip()
        if not titular_ocluido:
            continue
        indices_evaluar.append(idx)
        pares_ocluidos.append((oracion_evidencia, titular_ocluido))

    if not pares_ocluidos:
        return [{"palabra": t, "peso": 0.0} for t in tokens]

    # Evaluar todos los titulares ocluidos en un solo lote (más rápido en CPU)
    resultados_ocluidos = evaluar_nli_fn(pares_ocluidos)

    deltas: Dict[int, float] = {}
    for idx, probs_ocluido in zip(indices_evaluar, resultados_ocluidos):
        inc_ocluido = _score_incongruencia_nli(probs_ocluido)
        # Si quitar la palabra REDUCE la incongruencia, esa palabra estaba generando alerta (delta > 0).
        # Si quitar la palabra AUMENTA la incongruencia, esa palabra estaba alineada con el cuerpo (delta < 0).
        deltas[idx] = base_incongruencia - inc_ocluido

    max_abs = max((abs(v) for v in deltas.values()), default=0.0)
    escala = max(max_abs, 0.05)  # Evita amplificar ruido minúsculo cuando todos los deltas ~ 0

    mapa: List[Dict[str, object]] = []
    for idx, token in enumerate(tokens):
        if idx in deltas:
            peso = max(-1.0, min(1.0, deltas[idx] / escala))
            mapa.append({"palabra": token, "peso": round(peso, 4)})
        else:
            mapa.append({"palabra": token, "peso": 0.0})

    return mapa
