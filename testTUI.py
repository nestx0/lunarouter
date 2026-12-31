# Revisar el codigo a fondo, esta hecho con ia
#
import asyncio
import logging
import threading
from pathlib import Path

from dotenv import load_dotenv

from src.dataObjects.message import Message, Role
from src.harness import Harness  # Ajusta la ruta si harness.py está en otra subcarpeta
from src.router.router import LLMRouter
from tui import LunaTUI


def configurar_logging() -> None:
    Path("logs").mkdir(exist_ok=True)
    logging.basicConfig(
        filename="logs/luna.log",
        level=logging.INFO,  # Cambia a logging.DEBUG para ver los steps de Gemini
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        encoding="utf-8",
        force=True,  # Elimina posibles handlers de consola que añadan librerías al importar
    )
    logging.captureWarnings(
        True
    )  # Manda los warnings de Python al log en lugar de stderr
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def crear_backend(harness: Harness):
    loop = asyncio.new_event_loop()

    def _run_loop() -> None:
        asyncio.set_event_loop(loop)
        loop.run_forever()

    thread = threading.Thread(target=_run_loop, daemon=True)
    thread.start()

    def on_message(texto: str, emit) -> None:
        harness.set_emit(emit)
        msg = Message(role=Role.USER, content=texto)
        fut = asyncio.run_coroutine_threadsafe(harness.execute(msg), loop)
        respuesta = fut.result()

        if respuesta and respuesta.content:
            emit({"kind": "assistant", "text": respuesta.content, "agent_id": "main"})
        emit({"kind": "done", "text": "", "agent_id": "main"})

    def on_close() -> None:
        if loop.is_running():
            loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2)

    return on_message, on_close


def main() -> None:
    load_dotenv()
    configurar_logging()

    router = LLMRouter()
    harness = Harness(router)

    on_message, on_close = crear_backend(harness)
    LunaTUI(on_message, on_close=on_close).run()


if __name__ == "__main__":
    main()
