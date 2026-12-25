import asyncio
import base64
import mimetypes
from pathlib import Path

from src.dataObjects.listmanager import ListManager
from src.dataObjects.message import Message, Role
from src.exceptions.ownexceptions import LunaError, NoMoreProvidersError
from src.router.router import LLMRouter

IMAGE_PATH = Path("/path/to/your/image.jpg")


def provider_name(provider) -> str:
    model = getattr(provider, "model", None)
    return model.value if model else type(provider).__name__


async def test_classifier(router: LLMRouter) -> None:
    print("=== 1. PRUEBA DEL CLASIFICADOR ===")

    cases: list[tuple[str, list[Message], bool]] = [
        (
            "Historial > 12 mensajes (atajo sin gastar tokens)",
            [Message(role=Role.USER, content=f"Mensaje {i}") for i in range(13)],
            True,
        ),
        (
            "Simple: capital",
            [Message(role=Role.USER, content="¿Cuál es la capital de Francia?")],
            False,
        ),
        (
            "Simple: resumen corto",
            [
                Message(
                    role=Role.USER,
                    content="Resume en una frase qué es una lista en Python.",
                )
            ],
            False,
        ),
        (
            "Compleja: arquitectura distribuida",
            [
                Message(
                    role=Role.USER,
                    content=(
                        "Diseña una arquitectura distribuida tolerante a fallos "
                        "usando consenso Raft, analiza sus cuellos de botella "
                        "y propón cómo mitigar particiones de red."
                    ),
                )
            ],
            True,
        ),
        (
            "Compleja: migración con transacciones",
            [
                Message(
                    role=Role.USER,
                    content=(
                        "Elabora un plan detallado para migrar un monolito a "
                        "microservicios explicando el patrón Saga, "
                        "idempotencia y estrategias de rollback."
                    ),
                )
            ],
            True,
        ),
    ]

    for label, messages, expected in cases:
        is_complex = await router._is_complex(messages)
        providers = router._select_providers(is_complex, False, False)
        route = [provider_name(p) for p in providers]

        if len(messages) <= 12 and router._is_in_cooldown(ListManager.router):
            status = "ERROR (clasificador falló -> cooldown y cayó a False)"
        elif is_complex == expected:
            status = "OK"
        else:
            status = "INESPERADO"

        print(f"[{status}] {label}")
        print(f"   esperado={expected} | obtenido={is_complex} | ruta={route}")


async def test_end_to_end(router: LLMRouter) -> None:
    print("\n=== 2. PRUEBA COMPLETA (generate) ===")

    prompts = [
        "Dime en una frase qué hace un semáforo en programación concurrente.",
        (
            "Compara los monitores de Hoare frente a los semáforos en "
            "problemas de exclusión mutua y explica cuándo elegir cada uno."
        ),
    ]

    for text in prompts:
        print(f"\n> Prompt: {text}")
        try:
            response = await router.generate([Message(role=Role.USER, content=text)])
            print(f"< Respuesta: {response.content}")
        except NoMoreProvidersError as exc:
            print(f"[SIN PROVEEDORES] {exc}")
        except LunaError as exc:
            print(f"[ERROR CONTROLADO] {exc}")


async def main() -> None:
    router = LLMRouter(max_retries=1, cooldown=20)
    await test_classifier(router)
    await test_end_to_end(router)


if __name__ == "__main__":
    asyncio.run(main())
