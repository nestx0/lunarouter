import asyncio
import time

from src.dataObjects.message import Message, Role, ToolCall
from src.dataObjects.tools import TOOLS
from src.harness import Harness
from src.router.router import LLMRouter


async def run_case(
    harness: Harness,
    llamadas_turno: list[str],
    titulo: str,
    prompt: str,
    espera_tools: list[str],
    min_calls: int = 0,
) -> None:
    print(f"\n{'=' * 65}")
    print(f"PRUEBA: {titulo}")
    print(f"Prompt: {prompt}")
    print("-" * 65)

    llamadas_turno.clear()
    inicio = time.monotonic()

    try:
        respuesta = await harness.execute(Message(role=Role.USER, content=prompt))
    except Exception as exc:
        print(f"[EXCEPCIÓN NO CONTROLADA] {type(exc).__name__}: {exc}")
        return

    duracion = time.monotonic() - inicio
    print(f"< Respuesta ({duracion:.2f}s):\n{respuesta.content}")

    if espera_tools:
        faltan = [t for t in espera_tools if t not in llamadas_turno]
        if faltan:
            print(f"[AVISO] Se esperaba usar {espera_tools}, pero faltó: {faltan}")
        elif len(llamadas_turno) < min_calls:
            print(
                f"[AVISO] Se esperaban al menos {min_calls} llamadas a tools, "
                f"pero hubo {len(llamadas_turno)}: {llamadas_turno}"
            )
        else:
            print(f"[OK] Herramientas usadas ({len(llamadas_turno)}): {llamadas_turno}")
    else:
        if not llamadas_turno:
            print("[OK] Respondido en directo sin usar herramientas.")
        else:
            print(f"[INFO] El modelo decidió usar herramientas: {llamadas_turno}")


async def main() -> None:
    router = LLMRouter(max_retries=1, cooldown=20)
    harness = Harness(router=router, tools=TOOLS, max_steps=20)

    # Trazado ligero de _run_tool sin modificar la clase Harness
    llamadas_turno: list[str] = []
    original_run_tool = harness._run_tool

    def traced_run_tool(tc: ToolCall) -> str:
        llamadas_turno.append(tc.name)
        print(f"   [TOOL CALL] {tc.name}({tc.args})")
        resultado = original_run_tool(tc)
        preview = resultado if len(resultado) <= 400 else resultado[:400] + "..."
        print(f"   [TOOL RESULT]\n{preview}")
        return resultado

    harness._run_tool = traced_run_tool

    casos = [
        (
            "1. Respuesta directa (sin tools)",
            "¿Cuál es la capital de Portugal? Responde en una sola frase.",
            [],
            0,
        ),
        (
            "2. Tool ejecutar_python (cálculo exacto)",
            (
                "Usa la herramienta de Python para calcular la suma de los primeros "
                "500 números primos y dime el resultado exacto."
            ),
            ["ejecutar_python"],
            1,
        ),
        (
            "3. Tool buscar_internet (dato reciente)",
            (
                "Busca en internet quién ganó el Balón de Oro 2026 y en qué club "
                "jugaba. Incluye la URL de la fuente."
            ),
            ["buscar_internet"],
            1,
        ),
        (
            "4. Recuperación tras error en tool",
            (
                "Ejecuta primero exactamente este código Python: 'print(10 / 0)'. "
                "Cuando recibas el error, explica brevemente por qué falló y "
                "vuelve a ejecutar Python con 'print(10 / 2)' para dar el resultado."
            ),
            ["ejecutar_python"],
            2,
        ),
        (
            "5. Memoria conversacional entre turnos",
            "¿Qué número salió en la ejecución corregida del turno anterior?",
            [],
            0,
        ),
    ]

    # for titulo, prompt, espera_tools, min_calls in casos:
    #    await run_case(harness, llamadas_turno, titulo, prompt, espera_tools, min_calls)
    #    # Pequeña pausa para no chocar con el límite por minuto de la capa gratuita
    #    await asyncio.sleep(2)

    # print(f"\n{'=' * 65}")
    # print(f"Mensajes acumulados en history: {len(harness.history.getHistory())}")
    # print("Fin de las pruebas automáticas.")
    # print("Chat interactivo (escribe 'limpiar' para vaciar historial o 'salir'):")

    while True:
        texto = input("\nTú> ").strip()
        if not texto:
            continue
        if texto.lower() in ("salir", "exit", "quit"):
            break
        if texto.lower() == "limpiar":
            harness.history.clear()
            print("Historial limpiado.")
            continue

        llamadas_turno.clear()
        try:
            respuesta = await harness.execute(Message(role=Role.USER, content=texto))
            print(f"\nAsistente> {respuesta.content}")
        except Exception as exc:
            print(f"[EXCEPCIÓN] {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    asyncio.run(main())
