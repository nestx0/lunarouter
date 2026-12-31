import time


def stream_to_router(message: str, emit):
    """Simula un turno agéntico real en segundo plano.

    Llama a emit(event) donde event es un dict {"kind": ..., "text": ...}.
    Tipos de evento: status, error, tool_call, tool_result, assistant, done.
    No usa funciones de salida estándar para no corromper curses.
    """
    def emit_status(text):
        emit({"kind": "status", "text": text})

    def emit_error(text):
        emit({"kind": "error", "text": text})

    def emit_tool_call(text):
        emit({"kind": "tool_call", "text": text})

    def emit_tool_result(text):
        emit({"kind": "tool_result", "text": text})

    def emit_assistant(text):
        emit({"kind": "assistant", "text": text})

    def emit_done():
        emit({"kind": "done", "text": ""})

    # Paso 1: seleccionando orden de tarea compleja
    emit_status("Seleccionando orden de tarea compleja")
    time.sleep(0.5)

    # Paso 2: usando proveedor principal
    emit_status("Usando NVIDIA_SUPER")
    time.sleep(0.5)

    # Paso 3: rate limit / timeout -> fallback
    emit_error("Rate limit en NVIDIA_SUPER (reintentando en fallback)")
    time.sleep(0.4)

    emit_status("Usando GROQ_FAST_TEXT")
    time.sleep(0.4)

    # Paso 4: tool call simulada
    query = message[:60] if message else "consulta vacía"
    emit_tool_call(f"buscar_internet({{'query': '{query}'}})")
    time.sleep(0.5)

    # Paso 5: tool result simulado (varias líneas)
    tool_result = (
        f"Resultado de búsqueda para '{query}':\n"
        "- Fuente 1: datos relevantes sobre la consulta.\n"
        "- Fuente 2: contexto adicional y referencias cruzadas.\n"
        "- Fuente 3: resumen ejecutivo generado automáticamente.\n"
    )
    emit_tool_result(tool_result)
    time.sleep(0.4)

    # Paso 6: respuesta final del asistente (multilínea)
    assistant = (
        f"He recibido tu mensaje: \"{message}\"\n\n"
        "Tras procesar la consulta mediante el router de proveedores y ejecutar "
        "una búsqueda auxiliar, aquí tienes la respuesta sintetizada.\n\n"
        "Puedes seguir escribiendo para iniciar un nuevo turno."
    )
    emit_assistant(assistant)
    time.sleep(0.3)

    emit_done()
