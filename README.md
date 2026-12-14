# Detector Explicable de Incongruencias y Clickbait en Noticias

Aplicación web local (**100% offline** tras una descarga inicial única) de Procesamiento de Lenguaje Natural (PLN) en español orientada a detectar **incongruencias semánticas, contradicciones lógicas y clickbait** entre el titular y el cuerpo de una noticia, optimizada para ejecutarse en **CPU**.

---

## Resumen del Proyecto

El sistema implementa una **arquitectura híbrida de dos etapas + Explicabilidad (XAI)**:

1. **Recuperación Semántica (`MiniLM`):** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` genera embeddings de 384 dimensiones y selecciona las **Top-3 oraciones** del cuerpo más cercanas al titular por similitud del coseno.
2. **Razonamiento Lógico NLI (`mDeBERTa-v3`):** `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` evalúa cada par `(Oración Top-k, Titular)` para obtener probabilidades de **Implicación**, **Neutralidad** y **Contradicción**.
3. **Análisis Emocional y Estilístico (`BETO` + Reglas):** `finiteautomata/beto-sentiment-analysis` evalúa la polaridad emocional del titular junto con señales estilísticas de clickbait (exclamaciones, preguntas gancho, exceso de MAYÚSCULAS y palabras sensacionalistas).
4. **Explicabilidad (`XAI`):** Oclusión léxica (*Leave-One-Out*) sobre el titular para renderizar un **mapa de calor palabra por palabra** en la interfaz web.

### Clasificación en 4 clases

- **Congruente:** El cuerpo confirma fielmente el titular.
- **Exagerado / Clickbait:** Sensacionalismo o afirmaciones infladas sin respaldo lógico sólido.
- **Contradictorio:** El cuerpo niega, desmiente o invierte lo afirmado en el titular.
- **Desconectado:** El titular y el cuerpo tratan temas completamente distintos.

---

## Cómo ejecutar el proyecto (3 comandos)

Abre PowerShell en la carpeta `detector_clickbait_v2` (con tu entorno virtual `.venv` activado):

### 1. Instalar dependencias (PyTorch CPU + librerías)

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu; python -m pip install -r requirements.txt
```

### 2. Descargar los 3 modelos locales (solo la primera vez)

```powershell
python descargar_modelos.py
```

### 3. Iniciar la aplicación web

```powershell
python run.py
```

Una vez iniciado el servidor, abre en tu navegador: **<http://127.0.0.1:8000>**

---

## Evaluación comparativa (opcional)

Para ejecutar el benchmark de 100 noticias comparando **v1 (solo coseno)** vs **v2 (híbrido NLI)** y generar los reportes y gráficos PNG (300 dpi) en `evaluacion/resultados/`:

```powershell
python evaluacion/benchmark_v1_vs_v2.py
```

---

## Estructura del Proyecto

```text
detector_clickbait_v2/
├── README.md
├── requirements.txt
├── descargar_modelos.py
├── run.py
├── modelos_locales/             # Modelos descargados para ejecución 100% offline
├── app/
│   ├── config.py                # Rutas, umbrales calibrados y patrones de ruido/clickbait
│   ├── extractor.py             # Extracción por URL (trafilatura + BS4) y segmentación
│   ├── nlp_engine.py            # Pipeline híbrido (MiniLM + mDeBERTa NLI + BETO)
│   ├── xai.py                   # Oclusión léxica y detección estilística de clickbait
│   └── main.py                  # API FastAPI y servidor de plantilla
├── templates/
│   └── index.html               # Interfaz web responsiva con mapa de calor XAI
└── evaluacion/
    ├── dataset_evaluacion.json  # 100 noticias balanceadas (25 por clase)
    ├── benchmark_v1_vs_v2.py    # Script de evaluación y gráficos comparativos
    └── resultados/              # Reportes JSON/TXT y gráficos PNG (300 dpi)
```
