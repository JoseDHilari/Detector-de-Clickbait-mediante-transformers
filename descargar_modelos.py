"""
Script de descarga única de modelos preentrenados para ejecución 100% offline.
Descarga los 3 modelos en ./modelos_locales/:
  1. minilm: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
  2. mdeberta_nli: MoritzLaurer/mDeBERTa-v3-base-mnli-xnli
  3. beto_sentimiento: finiteautomata/beto-sentiment-analysis
"""

from pathlib import Path
import time
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSequenceClassification

BASE_DIR = Path(__file__).resolve().parent
MODELOS_DIR = BASE_DIR / "modelos_locales"

MODELOS = {
    "minilm": {
        "hf_id": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "tipo": "sentence_transformer",
        "destino": MODELOS_DIR / "minilm",
    },
    "mdeberta_nli": {
        "hf_id": "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
        "tipo": "seq_cls",
        "destino": MODELOS_DIR / "mdeberta_nli",
    },
    "beto_sentimiento": {
        "hf_id": "finiteautomata/beto-sentiment-analysis",
        "tipo": "seq_cls",
        "destino": MODELOS_DIR / "beto_sentimiento",
    },
}


def descargar_todo() -> None:
    MODELOS_DIR.mkdir(parents=True, exist_ok=True)
    inicio_global = time.perf_counter()

    for nombre, info in MODELOS.items():
        hf_id = info["hf_id"]
        destino: Path = info["destino"]
        print(f"\n[{nombre}] Descargando '{hf_id}' -> {destino} ...")
        t0 = time.perf_counter()

        destino.mkdir(parents=True, exist_ok=True)
        if info["tipo"] == "sentence_transformer":
            modelo = SentenceTransformer(hf_id)
            modelo.save(str(destino))
        else:
            tokenizer = AutoTokenizer.from_pretrained(hf_id)
            modelo = AutoModelForSequenceClassification.from_pretrained(hf_id)
            tokenizer.save_pretrained(str(destino))
            modelo.save_pretrained(str(destino))

        dt = time.perf_counter() - t0
        print(f"[{nombre}] Guardado correctamente en {dt:.1f}s.")

    total = time.perf_counter() - inicio_global
    print(f"\nDescarga completa en {total:.1f}s. Todos los modelos están listos para modo offline.")


if __name__ == "__main__":
    descargar_todo()
