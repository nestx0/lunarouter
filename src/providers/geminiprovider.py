import logging
import os

import httpx
from dotenv import load_dotenv

from src.dataObjects.message import Message, Role, ToolCall
from src.dataObjects.tools import Tool
from src.exceptions.ownexceptions import (
    AuthError,
    BadRequestError,
    ContextWindowExceededError,
    ProviderUnavailableError,
    ResponseError,
    TimeoutException,
    TokenLimitReached,
)
from src.providers.baseprovider import BaseLLMProvider

load_dotenv()
logger = logging.getLogger(__name__)

# El error 400 es el que pasa cuando no se hace una request buena
# Si el status es incomplete, entonces significa que se ha quedado sin tokens para
# la request, mirar si es el mismo error que un rate limit o que se acaban los tokens del dia

SYSTEM_INSTRUCTION = ""  # Nada por ahora


class GeminiProvider(BaseLLMProvider):
    """
    Clase para encapsular las llamadas a Gemini, su método generate acepta una lista
    de mensajes si necesitamos el historial (que hay que usarlo por si se usa un modelo)
    antes. La idea de ejecución es:

        g = GeminiHydrogenProvider()
        newMessage = g.generate(messages, tools)

    ...
    """

    URL = "https://generativelanguage.googleapis.com/v1beta/interactions"

    def __init__(
        self,
        temperature: float = 0.3,
        max_output_tokens: int = 16384,
        sys_inst: str = SYSTEM_INSTRUCTION,
    ) -> None:
        self.API_KEY = os.getenv("GEMINI_KEY")
        if not self.API_KEY:
            raise AuthError("Error con la API de Gemini")
        self.payload = {
            "model": "gemini-helium",
            "store": False,
            "input": None,
            "system_instruction": sys_inst,  # Modificar mas tarde
            "generation_config": {  # Modificar más tarde
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
            },
        }
        self.headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.API_KEY,
        }
        self.name = "Gemini Helium"

    def _format_tools(self, tools: list[Tool]) -> list[dict]:
        return [
            {
                "type": "function",
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            }
            for t in tools
        ]

    def _message_to_steps(
        self, message: Message, call_names: dict[str, str] | None = None
    ) -> list[dict]:
        steps: list[dict] = []

        # Caso 1: Resultado de una herramienta ejecutada previamente
        if message.role == Role.TOOL or message.tool_id is not None:
            if message.tool_id is None:
                raise BadRequestError("Un mensaje de rol TOOL requiere 'tool_id'.")
            name = (call_names or {}).get(message.tool_id, "")
            if not name:
                raise BadRequestError(
                    f"No se encontró el nombre de la función para tool_id='{message.tool_id}'."
                )
            steps.append(
                {
                    "type": "function_result",
                    "call_id": message.tool_id,
                    "name": name,
                    "result": message.content,
                }
            )
            return steps

        # Para que no se ralle si se han ejecutado herramientas antes
        if message.role == Role.ASSISTANT and message.raw_steps:
            return list(message.raw_steps)
        # Caso 2: Mensaje de usuario o texto del asistente
        content = []
        for a in message.attachments:
            content.append(
                {
                    "type": a.type,
                    "data": a.data,
                    "mime_type": a.mime_type,
                }
            )

        if message.content:
            content.append(
                {
                    "type": "text",
                    "text": message.content,
                }
            )

        if content:
            step_type = "user_input" if message.role == Role.USER else "model_output"
            steps.append(
                {
                    "type": step_type,
                    "content": content,
                }
            )

        # Caso 3: Llamadas a herramientas emitidas por el modelo en ese turno
        for tc in message.tool_calls:
            call_step = {
                "type": "function_call",
                "id": tc.id,
                "name": tc.name,
                "arguments": tc.args,
            }
            steps.append(call_step)

        return steps

    def _json_to_message(self, data: dict) -> Message:
        status = data.get("status")
        if status not in ("completed", "requires_action", "incomplete"):
            raise ResponseError(
                f"API call was not done correctly (status={status}): {data}"
            )

        if status == "incomplete":
            raise TokenLimitReached()

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        for step in data.get("steps", []):
            step_type = step.get("type")

            if step_type == "model_output":
                for block in step.get("content", []):
                    if block.get("type") == "text":
                        text_parts.append(block.get("text", ""))

            elif step_type == "function_call":
                logger.debug("[DEBUG Gemini steps] %s", data.get("steps", []))
                tool_calls.append(
                    ToolCall(
                        id=step["id"],
                        name=step["name"],
                        args=step.get("arguments", {}),
                    )
                )

        return Message(
            role=Role.ASSISTANT,
            content="".join(text_parts),
            tool_calls=tool_calls,
            raw_steps=data.get("steps", []),
        )

    async def generate(self, messages: list[Message], tools=None) -> Message:
        call_names: dict[str, str] = {
            tc.id: tc.name for m in messages for tc in m.tool_calls
        }
        steps: list[dict] = []
        for m in messages:
            steps.extend(self._message_to_steps(m, call_names))

        payload = {**self.payload, "input": steps}
        if tools:
            payload["tools"] = self._format_tools(tools)

        async with httpx.AsyncClient(timeout=30.0) as client:
            try:
                response = await client.post(
                    self.URL, headers=self.headers, json=payload
                )
            except httpx.TimeoutException as exc:
                raise TimeoutException("Timeout esperando respuesta de Gemini") from exc
            except httpx.RequestError as exc:
                raise ProviderUnavailableError(
                    "Error de red contactando a Gemini"
                ) from exc

        if response.is_error:
            logger.error(
                "Detalle del error de Gemini (%s): %s",
                response.status_code,
                response.text,
            )
            status = response.status_code

            if status == 400:
                body = response.text.lower()
                if any(
                    k in body
                    for k in ("context length", "maximum context", "too many tokens")
                ):
                    raise ContextWindowExceededError(response.text)
                raise BadRequestError(response.text)

            if status in (401, 403):
                raise AuthError(f"Error de autenticación ({status}): {response.text}")

            # 402 (cuota/crédito gratis agotado), 404 (modelo retirado), 429 (rate limit) y 5xx
            if status in (402, 404, 429) or status >= 500:
                raise ProviderUnavailableError(
                    f"Proveedor no disponible ({status}): {response.text}"
                )

            raise BadRequestError(f"Error HTTP {status}: {response.text}")

        try:
            data = response.json()
        except ValueError as exc:
            raise ResponseError(
                f"Respuesta no es JSON válido de Gemini: {response.text}"
            ) from exc

        return self._json_to_message(data)
