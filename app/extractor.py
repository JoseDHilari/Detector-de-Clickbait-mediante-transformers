"""
Módulo de ingesta, limpieza y segmentación de noticias (URL o texto plano).
Usa trafilatura como extractor principal, BeautifulSoup4 como respaldo y
spaCy (es_core_news_sm) con fallback automático a segmentador regex.
"""

from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional

import requests
from bs4 import BeautifulSoup
import trafilatura

from app.config import (
    MIN_LONGITUD_ORACION,
    PATRONES_RUIDO_PERIODISTICO,
    REQUEST_TIMEOUT_SECONDS,
    USER_AGENT,
)

logger = logging.getLogger(__name__)

# Carga opcional de spaCy con fallback seguro para Python 3.13 en Windows
_SPACY_NLP = None
_SPACY_DISPONIBLE = False
try:
    import spacy  # type: ignore

    try:
        _SPACY_NLP = spacy.load("es_core_news_sm", disable=["ner", "lemmatizer", "tagger"])
        _SPACY_DISPONIBLE = True
        logger.info("Segmentador spaCy (es_core_news_sm) cargado correctamente.")
    except Exception:
        _SPACY_NLP = None
        _SPACY_DISPONIBLE = False
        logger.info("Modelo es_core_news_sm no disponible; se usará segmentador regex.")
except Exception:
    _SPACY_NLP = None
    _SPACY_DISPONIBLE = False
    logger.info("spaCy no disponible en este entorno; se usará segmentador regex.")

# Expresiones regulares de limpieza
_RE_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_RE_EMAIL = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b")
_RE_ESPACIOS = re.compile(r"\s+")
_RE_CARACTERES_BASURA = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\ufeff]")

# Abreviaturas comunes en español que no deben romper oraciones
_ABREVIATURAS = (
    r"Sr", r"Sra", r"Srta", r"Dr", r"Dra", r"Ing", r"Lic", r"Prof",
    r"Mg", r"Ph", r"D", r"Av", r"Jr", r"No", r"Nro", r"Núm", r"Art",
    r"Cap", r"Pág", r"Tel", r"Fig", r"Vol", r"Etc", r"etc", r"Ej",
    r"vs", r"EE\.UU", r"U\.S", r"S\.A", r"S\.A\.C", r"S\.R\.L",
)
_RE_PROTECT_ABBR = re.compile(
    r"\b(" + "|".join(_ABREVIATURAS) + r")\.",
    re.IGNORECASE,
)
_RE_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+(?=[A-ZÁÉÍÓÚÑ¡¿\"'«(0-9])")


def _limpiar_texto_base(texto: str) -> str:
    """Elimina URLs, correos, caracteres de control y normaliza espacios."""
    if not texto:
        return ""
    texto = _RE_CARACTERES_BASURA.sub(" ", texto)
    texto = _RE_URL.sub(" ", texto)
    texto = _RE_EMAIL.sub(" ", texto)
    # Normaliza saltos de línea múltiples manteniendo separación de párrafos
    lineas = [_RE_ESPACIOS.sub(" ", ln).strip() for ln in texto.splitlines()]
    lineas = [ln for ln in lineas if ln]
    return "\n".join(lineas).strip()


def _limpiar_titular(titular: str) -> str:
    """Limpieza ligera del titular preservando contenido semántico."""
    if not titular:
        return ""
    limpio = _RE_CARACTERES_BASURA.sub(" ", titular)
    limpio = _RE_URL.sub(" ", limpio)
    limpio = _RE_EMAIL.sub(" ", limpio)
    return _RE_ESPACIOS.sub(" ", limpio).strip()


def _extraer_desde_url(url: str) -> Dict[str, str]:
    """Descarga una URL y extrae titular y cuerpo con trafilatura + respaldo BS4."""
    url = (url or "").strip()
    if not url:
        raise ValueError("Debe proporcionar una URL válida.")
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    headers = {
        "User-Agent": USER_AGENT,
        "Accept-Language": "es-PE,es-419;q=0.9,es;q=0.8,en;q=0.5",
    }
    try:
        resp = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT_SECONDS)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"No se pudo descargar la URL ({url}): {exc}") from exc

    # Asegurar codificación correcta
    if not resp.encoding or resp.encoding.lower() == "iso-8859-1":
        resp.encoding = resp.apparent_encoding or "utf-8"
    html = resp.text

    # 1. Intento principal con trafilatura
    cuerpo = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=False,
        favor_precision=False,
    ) or ""

    titular = ""
    try:
        metadata = trafilatura.extract_metadata(html)
        if metadata and metadata.title:
            titular = metadata.title.strip()
    except Exception:
        titular = ""

    soup = BeautifulSoup(html, "html.parser")

    # Respaldo para titular: <h1> -> og:title -> <title>
    if not titular:
        h1 = soup.find("h1")
        if h1 and h1.get_text(strip=True):
            titular = h1.get_text(" ", strip=True)
        else:
            og = soup.find("meta", property="og:title")
            if og and og.get("content"):
                titular = str(og["content"]).strip()
            elif soup.title and soup.title.string:
                titular = soup.title.string.strip()

    # 2. Respaldo para cuerpo con BeautifulSoup4 filtrando <p> > 40 caracteres
    if not cuerpo.strip():
        parrafos = []
        for p in soup.find_all("p"):
            txt = _RE_ESPACIOS.sub(" ", p.get_text(" ", strip=True)).strip()
            if len(txt) > 40:
                parrafos.append(txt)
        cuerpo = "\n".join(parrafos)

    if not titular.strip():
        raise ValueError("No se pudo extraer un titular de la página proporcionada.")
    if not cuerpo.strip():
        raise ValueError("No se pudo extraer el cuerpo de la noticia desde la URL.")

    return {
        "titular_original": titular.strip(),
        "cuerpo_raw": cuerpo.strip(),
    }


def extraer_datos(
    tipo_peticion: str,
    url: Optional[str] = None,
    titular_raw: Optional[str] = None,
    cuerpo_raw: Optional[str] = None,
) -> Dict[str, str]:
    """
    Obtiene el titular original y el cuerpo crudo según el tipo de petición:
    - "URL": extrae desde la web.
    - "TEXTO_PLANO": valida y limpia espacios extremos.
    """
    tipo = (tipo_peticion or "TEXTO_PLANO").strip().upper()
    if tipo == "URL":
        return _extraer_desde_url(url or "")

    if tipo == "TEXTO_PLANO":
        titular = (titular_raw or "").strip()
        cuerpo = (cuerpo_raw or "").strip()
        if not titular:
            raise ValueError("El titular no puede estar vacío.")
        if not cuerpo:
            raise ValueError("El cuerpo de la noticia no puede estar vacío.")
        return {
            "titular_original": titular,
            "cuerpo_raw": cuerpo,
        }

    raise ValueError(f"Tipo de petición no soportado: '{tipo_peticion}'. Use 'URL' o 'TEXTO_PLANO'.")


def _segmentar_regex(texto: str) -> List[str]:
    """Segmenta un texto en español en oraciones respetando abreviaturas comunes."""
    oraciones: List[str] = []
    for parrafo in texto.splitlines():
        parrafo = parrafo.strip()
        if not parrafo:
            continue
        protegido = _RE_PROTECT_ABBR.sub(r"\1<DOT>", parrafo)
        # También proteger decimales o siglas con puntos internos (ej. 3.5, S.A.)
        protegido = re.sub(r"(?<=\d)\.(?=\d)", "<DOT>", protegido)
        partes = _RE_SENT_SPLIT.split(protegido)
        for parte in partes:
            restaurada = parte.replace("<DOT>", ".").strip()
            if restaurada:
                oraciones.append(restaurada)
    return oraciones


def _es_ruido_periodistico(oracion: str) -> bool:
    """Devuelve True si la oración contiene patrones promocionales o de ruido."""
    for patron in PATRONES_RUIDO_PERIODISTICO:
        if patron.search(oracion):
            return True
    return False


def limpiar_y_segmentar(cuerpo_raw: str, titular_original: Optional[str] = None) -> Dict[str, object]:
    """
    Limpia el cuerpo, segmenta en oraciones válidas (>= 25 caracteres y sin ruido)
    y conserva una copia limpia del titular para recuperación semántica.
    """
    cuerpo_limpio = _limpiar_texto_base(cuerpo_raw)
    titular_limpio = _limpiar_titular(titular_original or "")

    if _SPACY_DISPONIBLE and _SPACY_NLP is not None:
        doc = _SPACY_NLP(cuerpo_limpio)
        candidatas = [sent.text.strip() for sent in doc.sents]
    else:
        candidatas = _segmentar_regex(cuerpo_limpio)

    oraciones_validas: List[str] = []
    vistas = set()
    for oracion in candidatas:
        oracion_norm = _RE_ESPACIOS.sub(" ", oracion).strip()
        if len(oracion_norm) < MIN_LONGITUD_ORACION:
            continue
        if _es_ruido_periodistico(oracion_norm):
            continue
        clave = oracion_norm.lower()
        if clave in vistas:
            continue
        vistas.add(clave)
        oraciones_validas.append(oracion_norm)

    # Si tras el filtrado no quedó ninguna oración pero hay texto útil, usar cuerpo limpio
    if not oraciones_validas and cuerpo_limpio:
        oraciones_validas = [_RE_ESPACIOS.sub(" ", cuerpo_limpio).strip()]

    return {
        "titular_original": (titular_original or "").strip(),
        "titular_limpio": titular_limpio,
        "oraciones": oraciones_validas,
        "segmentador": "spacy" if _SPACY_DISPONIBLE else "regex",
    }
