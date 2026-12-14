"""
Backend FastAPI para el Detector Explicable de Incongruencias y Clickbait v2.0.
Carga los modelos una sola vez mediante el evento lifespan y expone:
  - GET  /                -> Interfaz web (templates/index.html)
  - POST /api/v1/analizar -> Análisis híbrido + XAI en JSON
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from app.config import TEMPLATES_DIR
from app.extractor import extraer_datos
from app.nlp_engine import NLPEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine = NLPEngine.get_instance()
    engine.cargar_modelos()
    yield


app = FastAPI(
    title="Detector Explicable de Incongruencias y Clickbait v2.0",
    version="2.0.0",
    lifespan=lifespan,
)

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


class AnalizarRequest(BaseModel):
    tipo_peticion: str = Field(
        default="TEXTO_PLANO",
        description="Tipo de entrada: 'TEXTO_PLANO' o 'URL'",
    )
    url: Optional[str] = Field(default=None, description="URL de la noticia cuando tipo_peticion='URL'")
    titular_raw: Optional[str] = Field(default=None, description="Titular de la noticia")
    cuerpo_raw: Optional[str] = Field(default=None, description="Cuerpo completo de la noticia")
    activar_xai: bool = Field(default=True, description="Activa el mapa de calor explicable por oclusión")


@app.get("/", response_class=HTMLResponse)
async def inicio(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/api/v1/salud")
async def salud():
    engine = NLPEngine.get_instance()
    return {
        "estado": "ok",
        "modelos_cargados": engine._cargado,
        "version": "2.0.0",
    }


@app.post("/api/v1/analizar")
async def analizar_noticia(payload: AnalizarRequest):
    try:
        datos = extraer_datos(
            tipo_peticion=payload.tipo_peticion,
            url=payload.url,
            titular_raw=payload.titular_raw,
            cuerpo_raw=payload.cuerpo_raw,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    try:
        engine = NLPEngine.get_instance()
        resultado = engine.analizar(
            titular=datos["titular_original"],
            cuerpo=datos["cuerpo_raw"],
            activar_xai=payload.activar_xai,
        )
        return resultado
    except Exception as exc:
        logger.exception("Error inesperado durante el análisis NLP")
        raise HTTPException(status_code=500, detail=f"Error interno de análisis: {exc}") from exc
