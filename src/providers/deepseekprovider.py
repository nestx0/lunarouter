import json
import os

import httpx
from dotenv import load_dotenv

from src.dataObjects.message import Message, Role, ToolCall
from src.exceptions.ownexceptions import (
    AuthError,
    BadRequestError,
    ProviderUnavailableError,
    ResponseError,
    TimeoutException,
    TokenLimitReached,
)
from src.providers.baseprovider import BaseLLMProvider

load_dotenv()

# El error 400 es el que pasa cuando no se hace una request buena
# Si el status es incomplete, entonces significa que se ha quedado sin tokens para
# la request, mirar si es el mismo error que un rate limit o que se acaban los tokens del dia


class DeepSeekProvider(BaseLLMProvider):
    URL = "https://api.deepseek.com/chat/completions"
    API_KEY = os.getenv("DEEPSEEK_KEY")

    def __init__(self) -> None:
        self.system_prompt = "Eres un pez"  # Ya cambiaremos
        self.payload = {
            "model": "deepseek-flash",
            "thinking": {"type": "disabled"},
            "temperature": 0.4,
            "max_tokens": 1024,
        }
        # formato: Authorization: Bearer KEY
        self.headers = {"Authorization": f"Bearer {self.API_KEY}"}
        self.name = "DeepSeek"

    def _message_to_dict(self, message: Message) -> dict:
        # Es un resultado del tool
        if message.tool_id is not None:
            return {
                "role": "tool",
                "tool_call_id": message.tool_id,
                "content": message.content,
            }

        # Si es un texto normal
        role = message.role.value
        if role not in ("system", "user", "assistant"):
            raise ResponseError(f"Rol de mensaje no soportado: {message.role}")

        content = self._build_content(message) if role == "user" else message.content
        result = {"role": role, "content": content}
        # Pide tool
        if message.tool_calls:
            result["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": json.dumps(tc.args)},
                }
                for tc in message.tool_calls
            ]
        return result

    # Deepseek si no tiene attachment es un solo dict y si tiene es un list[dist]
    def _build_content(self, message: Message) -> str | list[dict]:
        if not message.attachments:
            return message.content

        parts = []
        for attachment in message.attachments:
            if not attachment.mime_type.startswith("image/"):
                continue  # Parece que solo acepta imagen, no se si asi funciona o no
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{attachment.mime_type};base64,{attachment.data}"
                    },
                    # Ejemplo: "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="},
                }
            )  # Esto puede haber problema, denpende de como el el a.data, si es de base 64 funciona bien si es de byte original explota

        if message.content:
            parts.append({"type": "text", "text": message.content})

        return parts

    def _json_to_message(self, data: dict) -> Message:
        choice = data["choices"][0]
        reason = choice["finish_reason"]

        if reason == "length":
            raise TokenLimitReached()
        if reason not in ("stop", "tool_calls"):
            raise ResponseError(f"Respuesta no válida (finish_reason={reason})")

        msg = choice["message"]
        tool_calls = []
        for tc in msg.get("tool_calls") or []:
            tool_calls.append(
                ToolCall(
                    id=tc["id"],
                    name=tc["function"]["name"],
                    args=json.loads(tc["function"]["arguments"]),
                )
            )

        return Message(
            role=Role.ASSISTANT,
            content=msg.get("content") or "",
            tool_calls=tool_calls,
        )

    async def generate(self, messages: list[Message], tools=None) -> Message:
        if not self.API_KEY:
            raise AuthError("Falta la variable de entorno 'DEEPSEEK_KEY'")

        history = [{"role": "system", "content": self.system_prompt}]
        for m in messages:
            history.append(self._message_to_dict(m))

        payload = {**self.payload, "messages": history}
        if tools:
            raise BadRequestError(
                "DeepSeek web search cannot be combined with function tools."
            )
        payload["tools"] = [
            {"type": "deepseek_web_search", "name": "deepseek_web_search"}
        ]

        async with httpx.AsyncClient(timeout=60.0) as client:
            try:
                response = await client.post(
                    self.URL, headers=self.headers, json=payload
                )
            except httpx.TimeoutException as exc:
                raise TimeoutException(
                    "Timeout esperando respuesta de DeepSeek"
                ) from exc
            except httpx.RequestError as exc:
                raise ProviderUnavailableError(
                    f"Error de red contactando a DeepSeek: {exc}"
                ) from exc

        if response.is_error:
            status = response.status_code
            if status in (401, 403):
                raise AuthError(f"Error de autenticación ({status}): {response.text}")
            if status in (402, 404, 429) or status >= 500:
                raise ProviderUnavailableError(
                    f"DeepSeek no disponible ({status}): {response.text}"
                )
            raise BadRequestError(f"Error HTTP {status}: {response.text}")

        try:
            data = response.json()
        except ValueError as exc:
            raise ResponseError(
                f"DeepSeek devolvió una respuesta que no es JSON: {response.text}"
            ) from exc

        return self._json_to_message(data)
