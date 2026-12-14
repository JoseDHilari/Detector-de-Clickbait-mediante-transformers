"""
Motor NLP Híbrido 100% Offline (Etapa 1: MiniLM, Etapa 2: mDeBERTa-v3 NLI,
Etapa 3: BETO Sentimiento, Etapa 4: Motor de Decisión 4 Clases, Etapa 5: XAI).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.config import (
    BETO_SENTIMENT_PATH,
    CLASE_CLICKBAIT,
    CLASE_CONGRUENTE,
    CLASE_CONTRADICTORIO,
    CLASE_DESCONECTADO,
    MAX_CHARS_BETO,
    MDEBERTA_NLI_PATH,
    MINILM_PATH,
    PESO_BAJA_SIMILITUD,
    PESO_CLICKBAIT_ESTILO,
    PESO_CONTRADICCION,
    PESO_FALTA_IMPLICACION,
    TOP_K_ORACIONES,
    UMBRAL_CONGRUENTE_CLICKBAIT_MAX,
    UMBRAL_CONGRUENTE_ENTAIL,
    UMBRAL_CONGRUENTE_SIM,
    UMBRAL_CONTRADICCION_MIN,
    UMBRAL_DESCONECTADO_ENTAIL,
    UMBRAL_DESCONECTADO_SIM,
)
from app.extractor import limpiar_y_segmentar
from app.xai import analizar_rasgos_clickbait, calcular_mapa_calor_xai

logger = logging.getLogger(__name__)


class NLPEngine:
    """Singleton que carga los 3 modelos locales una sola vez para inferencia en CPU."""

    _instance: Optional["NLPEngine"] = None

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.minilm: Optional[SentenceTransformer] = None
        self.nli_tokenizer = None
        self.nli_model = None
        self.nli_label_map: Dict[str, int] = {}
        self.beto_tokenizer = None
        self.beto_model = None
        self.beto_id2label: Dict[int, str] = {}
        self._cargado = False

    @classmethod
    def get_instance(cls) -> "NLPEngine":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @staticmethod
    def _verificar_carpeta_modelo(ruta: Path, nombre: str) -> None:
        if not ruta.exists() or not any(ruta.iterdir()):
            raise FileNotFoundError(
                f"No se encontró el modelo local '{nombre}' en '{ruta}'. "
                "Ejecute primero 'python descargar_modelos.py' para descargar los modelos."
            )

    def cargar_modelos(self) -> None:
        """Carga los 3 modelos desde ./modelos_locales/ con local_files_only=True."""
        if self._cargado:
            return

        t0 = time.perf_counter()
        self._verificar_carpeta_modelo(MINILM_PATH, "minilm")
        self._verificar_carpeta_modelo(MDEBERTA_NLI_PATH, "mdeberta_nli")
        self._verificar_carpeta_modelo(BETO_SENTIMENT_PATH, "beto_sentimiento")

        logger.info("Cargando modelos locales en modo 100%% offline (CPU)...")

        # 1. Bi-Encoder MiniLM
        self.minilm = SentenceTransformer(
            str(MINILM_PATH),
            device="cpu",
            local_files_only=True,
        )

        # 2. Modelo NLI mDeBERTa-v3
        self.nli_tokenizer = AutoTokenizer.from_pretrained(
            str(MDEBERTA_NLI_PATH),
            local_files_only=True,
        )
        self.nli_model = AutoModelForSequenceClassification.from_pretrained(
            str(MDEBERTA_NLI_PATH),
            local_files_only=True,
        )
        self.nli_model.to(self.device)
        self.nli_model.eval()
        self.nli_label_map = self._mapear_etiquetas_nli(self.nli_model.config.id2label)

        # 3. Modelo de Sentimiento BETO
        self.beto_tokenizer = AutoTokenizer.from_pretrained(
            str(BETO_SENTIMENT_PATH),
            local_files_only=True,
        )
        self.beto_model = AutoModelForSequenceClassification.from_pretrained(
            str(BETO_SENTIMENT_PATH),
            local_files_only=True,
        )
        self.beto_model.to(self.device)
        self.beto_model.eval()
        self.beto_id2label = {
            int(k): str(v).upper() for k, v in self.beto_model.config.id2label.items()
        }

        self._cargado = True
        dt = time.perf_counter() - t0
        logger.info("Modelos cargados correctamente en %.2fs. Mapa NLI: %s", dt, self.nli_label_map)

    @staticmethod
    def _mapear_etiquetas_nli(id2label: Dict[int, str]) -> Dict[str, int]:
        """Normaliza las etiquetas del modelo NLI a entailment, neutral y contradiction."""
        mapa: Dict[str, int] = {}
        for idx, etiqueta in id2label.items():
            et_norm = str(etiqueta).strip().lower()
            if "entail" in et_norm:
                mapa["entailment"] = int(idx)
            elif "contra" in et_norm:
                mapa["contradiction"] = int(idx)
            elif "neut" in et_norm:
                mapa["neutral"] = int(idx)
        if len(mapa) != 3:
            raise ValueError(f"Etiquetas NLI inesperadas en id2label: {id2label}")
        return mapa

    def _asegurar_cargado(self) -> None:
        if not self._cargado:
            self.cargar_modelos()

    # ------------------------------------------------------------------
    # Etapa 1: Recuperación Semántica (MiniLM)
    # ------------------------------------------------------------------
    def recuperar_top_oraciones(
        self,
        titular_limpio: str,
        oraciones: List[str],
        top_k: int = TOP_K_ORACIONES,
    ) -> Tuple[List[Dict[str, object]], float]:
        """Codifica titular y oraciones con MiniLM y devuelve Top-k por similitud coseno."""
        self._asegurar_cargado()
        assert self.minilm is not None

        if not oraciones:
            return [], 0.0

        textos = [titular_limpio] + oraciones
        embeddings = self.minilm.encode(
            textos,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        emb_titular = embeddings[0]
        emb_oraciones = embeddings[1:]
        similitudes = np.dot(emb_oraciones, emb_titular)

        indices_ordenados = np.argsort(similitudes)[::-1][:top_k]
        top_oraciones: List[Dict[str, object]] = []
        for idx in indices_ordenados:
            sim = float(np.clip(similitudes[idx], -1.0, 1.0))
            top_oraciones.append({
                "oracion": oraciones[int(idx)],
                "similitud": round(sim, 4),
            })

        similitud_max = float(top_oraciones[0]["similitud"]) if top_oraciones else 0.0
        return top_oraciones, similitud_max

    # ------------------------------------------------------------------
    # Etapa 2: Razonamiento Lógico NLI (mDeBERTa-v3)
    # ------------------------------------------------------------------
    def evaluar_nli_lote(self, pares: List[Tuple[str, str]]) -> List[Dict[str, float]]:
        """
        Evalúa una lista de pares (premise, hypothesis) con mDeBERTa-v3 NLI
        y devuelve probabilidades normalizadas {entailment, neutral, contradiction}.
        """
        self._asegurar_cargado()
        if not pares:
            return []

        premisas = [p[0] for p in pares]
        hipotesis = [p[1] for p in pares]

        entradas = self.nli_tokenizer(
            premisas,
            hipotesis,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        entradas = {k: v.to(self.device) for k, v in entradas.items()}

        with torch.no_grad():
            logits = self.nli_model(**entradas).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        idx_ent = self.nli_label_map["entailment"]
        idx_neu = self.nli_label_map["neutral"]
        idx_con = self.nli_label_map["contradiction"]

        resultados: List[Dict[str, float]] = []
        for fila in probs:
            resultados.append({
                "entailment": float(fila[idx_ent]),
                "neutral": float(fila[idx_neu]),
                "contradiction": float(fila[idx_con]),
            })
        return resultados

    # ------------------------------------------------------------------
    # Etapa 3: Análisis Emocional (BETO)
    # ------------------------------------------------------------------
    def analizar_sentimiento_beto(self, titular_original: str) -> Dict[str, object]:
        """Evalúa el titular original (hasta 512 caracteres) con BETO."""
        self._asegurar_cargado()
        texto = (titular_original or "")[:MAX_CHARS_BETO]
        entradas = self.beto_tokenizer(
            texto,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        entradas = {k: v.to(self.device) for k, v in entradas.items()}

        with torch.no_grad():
            logits = self.beto_model(**entradas).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]

        idx_max = int(np.argmax(probs))
        etiqueta = self.beto_id2label.get(idx_max, "NEU")
        certeza = float(probs[idx_max])
        distribucion = {
            self.beto_id2label.get(i, str(i)): round(float(p), 4)
            for i, p in enumerate(probs)
        }
        return {
            "etiqueta": etiqueta,
            "certeza": round(certeza, 4),
            "probabilidades": distribucion,
        }

    # ------------------------------------------------------------------
    # Etapa 4: Motor de Decisión Híbrido (4 Clases)
    # ------------------------------------------------------------------
    @staticmethod
    def clasificar_hibrido(
        similitud_max: float,
        max_entailment: float,
        max_contradiction: float,
        rasgos_clickbait_score: float,
    ) -> Tuple[str, float]:
        """
        Aplica las 4 reglas del motor híbrido y calcula el índice de riesgo (0 a 100%).
        """
        # Regla 1: Desconectado
        if similitud_max < UMBRAL_DESCONECTADO_SIM and max_entailment < UMBRAL_DESCONECTADO_ENTAIL:
            etiqueta = CLASE_DESCONECTADO
        # Regla 2: Contradictorio
        elif max_contradiction >= UMBRAL_CONTRADICCION_MIN and max_contradiction > max_entailment:
            etiqueta = CLASE_CONTRADICTORIO
        # Regla 3: Congruente
        elif (
            max_entailment >= UMBRAL_CONGRUENTE_ENTAIL
            and similitud_max >= UMBRAL_CONGRUENTE_SIM
            and rasgos_clickbait_score < UMBRAL_CONGRUENTE_CLICKBAIT_MAX
        ):
            etiqueta = CLASE_CONGRUENTE
        # Regla 4: Exagerado / Clickbait
        else:
            etiqueta = CLASE_CLICKBAIT

        # Índice de riesgo continuo (0 a 100%)
        sim_norm = float(np.clip(similitud_max, 0.0, 1.0))
        riesgo_bruto = (
            PESO_CONTRADICCION * max_contradiction
            + PESO_FALTA_IMPLICACION * (1.0 - max_entailment)
            + PESO_BAJA_SIMILITUD * (1.0 - sim_norm)
            + PESO_CLICKBAIT_ESTILO * rasgos_clickbait_score
        )
        indice_riesgo = round(float(np.clip(riesgo_bruto, 0.0, 1.0) * 100.0), 2)
        return etiqueta, indice_riesgo

    # ------------------------------------------------------------------
    # Pipeline Completo
    # ------------------------------------------------------------------
    def analizar(
        self,
        titular: str,
        cuerpo: str,
        activar_xai: bool = True,
    ) -> Dict[str, object]:
        """Ejecuta el pipeline completo de 5 etapas y devuelve el resultado estructurado."""
        self._asegurar_cargado()
        t0 = time.perf_counter()

        prep = limpiar_y_segmentar(cuerpo_raw=cuerpo, titular_original=titular)
        titular_original: str = str(prep["titular_original"])
        titular_limpio: str = str(prep["titular_limpio"]) or titular_original
        oraciones: List[str] = list(prep["oraciones"])

        # Etapa 1: Recuperación Semántica (MiniLM)
        top_oraciones, similitud_max = self.recuperar_top_oraciones(
            titular_limpio=titular_limpio,
            oraciones=oraciones,
            top_k=TOP_K_ORACIONES,
        )

        # Etapa 2: Razonamiento Lógico NLI (mDeBERTa-v3)
        pares_nli = [(str(item["oracion"]), titular_original) for item in top_oraciones]
        resultados_nli = self.evaluar_nli_lote(pares_nli)

        if resultados_nli:
            idx_best_ent = int(np.argmax([r["entailment"] for r in resultados_nli]))
            idx_best_con = int(np.argmax([r["contradiction"] for r in resultados_nli]))

            max_entailment = float(resultados_nli[idx_best_ent]["entailment"])
            oracion_respaldo = str(top_oraciones[idx_best_ent]["oracion"])
            probs_respaldo = resultados_nli[idx_best_ent]

            max_contradiction = float(resultados_nli[idx_best_con]["contradiction"])
            oracion_contradiccion = str(top_oraciones[idx_best_con]["oracion"])
            probs_contradiccion = resultados_nli[idx_best_con]

            avg_neutral = float(np.mean([r["neutral"] for r in resultados_nli]))
        else:
            max_entailment = 0.0
            max_contradiction = 0.0
            avg_neutral = 1.0
            oracion_respaldo = ""
            oracion_contradiccion = ""
            probs_respaldo = {"entailment": 0.0, "neutral": 1.0, "contradiction": 0.0}
            probs_contradiccion = probs_respaldo

        # Etapa 3: Análisis Emocional (BETO) + Rasgos Estilísticos
        sentimiento_beto = self.analizar_sentimiento_beto(titular_original)
        rasgos_clickbait = analizar_rasgos_clickbait(titular_original)
        rasgos_score = float(rasgos_clickbait["score"])

        # Etapa 4: Motor de Decisión Híbrido
        etiqueta, indice_riesgo = self.clasificar_hibrido(
            similitud_max=similitud_max,
            max_entailment=max_entailment,
            max_contradiction=max_contradiction,
            rasgos_clickbait_score=rasgos_score,
        )

        # Etapa 5: Explicabilidad XAI (Oclusión Léxica)
        mapa_calor_xai: List[Dict[str, object]] = []
        if activar_xai and top_oraciones:
            if etiqueta == CLASE_CONTRADICTORIO:
                oracion_xai = oracion_contradiccion
                probs_base_xai = probs_contradiccion
            else:
                oracion_xai = oracion_respaldo
                probs_base_xai = probs_respaldo
            mapa_calor_xai = calcular_mapa_calor_xai(
                titular=titular_original,
                oracion_evidencia=oracion_xai,
                evaluar_nli_fn=self.evaluar_nli_lote,
                probs_base=probs_base_xai,
            )

        latencia_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "etiqueta": etiqueta,
            "indice_riesgo": indice_riesgo,
            "titular_analizado": titular_original,
            "similitud_max": round(similitud_max, 4),
            "nli": {
                "entailment": round(max_entailment, 4),
                "neutral": round(avg_neutral, 4),
                "contradiction": round(max_contradiction, 4),
                "entailment_pct": round(max_entailment * 100.0, 2),
                "neutral_pct": round(avg_neutral * 100.0, 2),
                "contradiction_pct": round(max_contradiction * 100.0, 2),
            },
            "evidencias": {
                "oracion_respaldo": oracion_respaldo,
                "oracion_contradiccion": oracion_contradiccion,
                "top_oraciones": [
                    {
                        "oracion": item["oracion"],
                        "similitud": item["similitud"],
                        "nli": {
                            "entailment": round(nli_r["entailment"], 4),
                            "neutral": round(nli_r["neutral"], 4),
                            "contradiction": round(nli_r["contradiction"], 4),
                        },
                    }
                    for item, nli_r in zip(top_oraciones, resultados_nli)
                ],
            },
            "sentimiento_beto": sentimiento_beto,
            "rasgos_clickbait": rasgos_clickbait,
            "mapa_calor_xai": mapa_calor_xai,
            "xai_activado": activar_xai,
            "total_oraciones_analizadas": len(oraciones),
            "segmentador": prep["segmentador"],
            "latencia_ms": latencia_ms,
        }
