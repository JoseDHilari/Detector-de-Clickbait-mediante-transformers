"""
Configuración centralizada: rutas offline, constantes, umbrales calibrados,
patrones de ruido periodístico y señales estilísticas de clickbait en español.
"""

from pathlib import Path
import re

# Rutas base del proyecto
APP_DIR = Path(__file__).resolve().parent
BASE_DIR = APP_DIR.parent
MODELOS_DIR = BASE_DIR / "modelos_locales"
TEMPLATES_DIR = BASE_DIR / "templates"

# Rutas locales de los 3 modelos (100% offline)
MINILM_PATH = MODELOS_DIR / "minilm"
MDEBERTA_NLI_PATH = MODELOS_DIR / "mdeberta_nli"
BETO_SENTIMENT_PATH = MODELOS_DIR / "beto_sentimiento"

# Parámetros del pipeline
TOP_K_ORACIONES = 3
MIN_LONGITUD_ORACION = 25
MAX_CHARS_BETO = 512
REQUEST_TIMEOUT_SECONDS = 10
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

# Etiquetas de clasificación (4 clases)
CLASE_CONGRUENTE = "Congruente"
CLASE_CLICKBAIT = "Exagerado / Clickbait"
CLASE_CONTRADICTORIO = "Contradictorio"
CLASE_DESCONECTADO = "Desconectado"

CLASES_ORDENADAS = [
    CLASE_CONGRUENTE,
    CLASE_CLICKBAIT,
    CLASE_CONTRADICTORIO,
    CLASE_DESCONECTADO,
]

# Umbrales calibrados del Motor de Decisión Híbrido (v2)
UMBRAL_DESCONECTADO_SIM = 0.42
UMBRAL_DESCONECTADO_ENTAIL = 0.35

UMBRAL_CONTRADICCION_MIN = 0.50

UMBRAL_CONGRUENTE_ENTAIL = 0.50
UMBRAL_CONGRUENTE_SIM = 0.55
UMBRAL_CONGRUENTE_CLICKBAIT_MAX = 0.60

# Umbral del modelo Baseline v1 (solo similitud del coseno)
UMBRAL_BASELINE_V1 = 0.68

# Pesos para el cálculo del Índice de Riesgo (0 a 100%)
PESO_CONTRADICCION = 0.40
PESO_FALTA_IMPLICACION = 0.25
PESO_BAJA_SIMILITUD = 0.20
PESO_CLICKBAIT_ESTILO = 0.15

# Patrones de ruido periodístico / promocional a descartar del cuerpo
PATRONES_RUIDO_PERIODISTICO = [
    re.compile(r"\bte puede interesar\b", re.IGNORECASE),
    re.compile(r"\blee tambi[eé]n\b", re.IGNORECASE),
    re.compile(r"\bmira tambi[eé]n\b", re.IGNORECASE),
    re.compile(r"\bsigue nuestro canal\b", re.IGNORECASE),
    re.compile(r"\b[uú]nete a nuestro canal\b", re.IGNORECASE),
    re.compile(r"\bvideo recomendado\b", re.IGNORECASE),
    re.compile(r"\bsuscr[ií]bete\b", re.IGNORECASE),
    re.compile(r"\bcomparte esta nota\b", re.IGNORECASE),
    re.compile(r"\bnotas relacionadas\b", re.IGNORECASE),
    re.compile(r"\bsigue leyendo\b", re.IGNORECASE),
    re.compile(r"\bhaz clic aqu[ií]\b", re.IGNORECASE),
    re.compile(r"\bdescarga nuestra app\b", re.IGNORECASE),
    re.compile(r"\bent[eé]rate aqu[ií]\b", re.IGNORECASE),
    re.compile(r"\bver m[aá]s noticias\b", re.IGNORECASE),
    re.compile(r"\bs[ií]guenos en\b", re.IGNORECASE),
    re.compile(r"\bnewsletter\b", re.IGNORECASE),
]

# Palabras y frases gancho de clickbait / sensacionalismo en español
PATRONES_CLICKBAIT = [
    r"no podr[aá]s creer",
    r"no vas a creer",
    r"jam[aá]s imaginaste",
    r"lo que nadie te cont[oó]",
    r"te dejar[aá] sin palabras",
    r"cambia tu vida",
    r"100%\s*garantizado",
    r"alerta m[aá]xima",
    r"[uú]ltimo minuto",
    r"\bsecreto[s]?\b",
    r"\burgente\b",
    r"\bimpactante[s]?\b",
    r"\bmilagros[oa][s]?\b",
    r"\bdefinitiv[oa][s]?\b",
    r"\besc[aá]ndalo[s]?\b",
    r"\bincre[ií]ble[s]?\b",
    r"\bbrutal(?:es)?\b",
    r"\bviral(?:es)?\b",
    r"\bins[oó]lit[oa][s]?\b",
    r"\basombros[oa][s]?\b",
    r"\baterrador(?:a|es)?\b",
    r"\bimpresionante[s]?\b",
    r"\bdesgarrador(?:a|es)?\b",
    r"\bterrible[s]?\b",
    r"\bbomba\b",
    r"\bestalla[n]?\b",
    r"\bdestruye[n]?\b",
    r"\barruina[n]?\b",
    r"\bcolapsa[n]?\b",
    r"\bterror\b",
    r"\bcaos total\b",
    r"\brevoluciona[n]?\b",
    r"\bfuror\b",
    r"\btruco\b",
    r"\bpara siempre\b",
    r"\bnunca m[aá]s\b",
    r"\ben segundos\b",
    r"\ben minutos\b",
    r"\bdescubre\b",
    r"\brevelan\b",
]

PATRONES_CLICKBAIT_COMPILADOS = [
    (patron, re.compile(patron, re.IGNORECASE)) for patron in PATRONES_CLICKBAIT
]

# Stopwords cortas en español ignoradas durante la oclusión léxica XAI
STOPWORDS_XAI = {
    "el", "la", "los", "las", "un", "una", "unos", "unas",
    "de", "del", "al", "a", "en", "y", "e", "o", "u",
    "por", "para", "con", "sin", "sobre", "entre", "hacia",
    "desde", "hasta", "se", "su", "sus", "que", "es", "son",
    "fue", "han", "ha", "le", "les", "lo", "me", "te", "nos",
    "mi", "tu", "su", "este", "esta", "estos", "estas", "ese",
    "esa", "como", "pero", "si", "ya", "muy", "mas", "más",
}
