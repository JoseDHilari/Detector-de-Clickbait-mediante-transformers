"""
Script de entrada para levantar el servidor Uvicorn sin recarga duplicada
(evita cargar dos veces los modelos NLP en memoria).
"""

import uvicorn


def main() -> None:
    uvicorn.run(
        "app.main:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
