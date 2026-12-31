import json
import logging
import os
from enum import Enum
from typing import Any

import httpx
from dotenv import load_dotenv

from src.dataObjects.message import Attachment, Message, Role, ToolCall
from src.dataObjects.tools import Tool
from src.exceptions.ownexceptions import (
    AuthError,
    BadRequestError,
    ContextWindowExceededError,
    ProviderUnavailableError,
    ResponseError,
    TimeoutException,
    TokenLimitReached,
    UnsupportedFormatError,
)
from src.providers.baseprovider import BaseLLMProvider

load_dotenv()
logger = logging.getLogger(__name__)


class ModelName(str, Enum):
    GROQ_ROUTER = "openai/gpt-oss-20b"
    GROQ_FAST = "qwen/qwen3.8-27b"
    # Alternativa estable en Groq (Production, solo texto)
    GROQ_FAST_TEXT = "openai/gpt-oss-120b"
    # Pesado / fallback principal de Gemini (SambaNova, solo texto)
    SAMBA_FALLBACK = "GLM-5.3"
    # Alternativa multimodal en SambaNova (texto, imagen, vídeo)
    SAMBA_FALLBACK_MULTIMODAL = "MiniMax-M3.1-Flash"
    NVIDIA_SUPER = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    NVIDIA_ULTRA = "nvidia/nemotron-3-ultra-550b-a55b"


# Configuración de cada modelo
MODEL_CONFIG: dict[ModelName, dict[str, Any]] = {
    ModelName.GROQ_ROUTER: {
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "api_key_env": "GROQ_API_KEY",
        "supports_vision": False,
    },
    ModelName.GROQ_FAST: {
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "api_key_env": "GROQ_API_KEY",
        "supports_vision": True,
    },
    ModelName.GROQ_FAST_TEXT: {
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "api_key_env": "GROQ_API_KEY",
        "supports_vision": False,
    },
    ModelName.SAMBA_FALLBACK: {
        "url": "https://api.sambanova.ai/v1/chat/completions",
        "api_key_env": "SAMBANOVA_API_KEY",
        "supports_vision": False,
    },
    ModelName.SAMBA_FALLBACK_MULTIMODAL: {
        "url": "https://api.sambanova.ai/v1/chat/completions",
        "api_key_env": "SAMBANOVA_API_KEY",
        "supports_vision": True,
    },
    ModelName.NVIDIA_SUPER: {
        "url": "https://integrate.api.nvidia.com/v1/chat/completions",
        "api_key_env": "NVIDIA_API_KEY",
        "supports_vision": True,
    },
    ModelName.NVIDIA_ULTRA: {
        "url": "https://integrate.api.nvidia.com/v1/chat/completions",
        "api_key_env": "NVIDIA_API_KEY",
        "supports_vision": False,
    },
}


class OpenAIProvider(BaseLLMProvider):
    """
    Provider genérico para APIs compatibles con OpenAI Chat Completions
    (Groq y SambaNova) siguiendo las reglas multimodales y de tool calling
    del estándar de OpenAI.

    Uso:
        router = OpenAIProvider(ModelName.GROQ_ROUTER, reasoning_effort="low")
        msg = await router.generate(messages)
    """

    def __init__(
        self,
        model: ModelName,
        system_instruction: str = "",
        temperature: float | None = 0.4,
        max_completion_tokens: int = 16384,
        reasoning_effort: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.model = ModelName(model)
        self._config = MODEL_CONFIG[self.model]

        api_key_env = self._config["api_key_env"]
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise AuthError(f"Falta la variable de entorno '{api_key_env}'")

        self.url: str = self._config["url"]
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        self.system_instruction = system_instruction
        self.temperature = temperature
        self.max_completion_tokens = max_completion_tokens
        self.reasoning_effort = reasoning_effort

        self.name = self.model.name
        self.timeout = timeout

    def _format_tools(self, tools: list[Tool]):
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in tools
        ]

    def _attachment_to_part(self, attachment: Attachment) -> dict[str, Any]:
        mime = attachment.mime_type.lower()

        # Imagen: OpenAI espera image_url (URL pública o data URI en base64)
        if attachment.type == "image" or mime.startswith("image/"):
            if not self._config["supports_vision"]:
                raise UnsupportedFormatError(
                    f"El modelo '{self.model.value}' no soporta imágenes."
                )
            if attachment.data.startswith(("http://", "https://", "data:")):
                url = attachment.data
            else:
                url = f"data:{attachment.mime_type};base64,{attachment.data}"
            return {
                "type": "image_url",
                "image_url": {"url": url},
            }

        # Audio: el estándar Chat Completions admite mp3/wav (no ogg nativo)
        if attachment.type == "audio" or mime.startswith("audio/"):
            audio_format = mime.split("/")[-1].replace("mpeg", "mp3")
            return {
                "type": "input_audio",
                "input_audio": {
                    "data": attachment.data,
                    "format": audio_format,
                },
            }

        # Archivos (ej. application/pdf): bloque estándar "file"
        if attachment.type == "file" or mime == "application/pdf":
            return {
                "type": "file",
                "file": {
                    "filename": os.path.basename(attachment.file_path),
                    "file_data": f"data:{attachment.mime_type};base64,{attachment.data}",
                },
            }

        raise UnsupportedFormatError(
            f"Tipo de adjunto no soportado en formato OpenAI: {attachment.mime_type}"
        )

    def _message_to_openai(self, message: Message) -> dict[str, Any]:
        # Caso 1: Resultado de una herramienta ejecutada previamente
        if message.role == Role.TOOL or message.tool_id is not None:
            if message.tool_id is None:
                raise BadRequestError("Un mensaje de rol TOOL requiere 'tool_id'.")
            return {
                "role": "tool",
                "tool_call_id": message.tool_id,
                "content": message.content,
            }

        # Caso 2: Instrucción de sistema dentro del historial
        if message.role == Role.SYSTEM:
            return {
                "role": "system",
                "content": message.content,
            }

        # Caso 3: Respuesta del asistente (texto y/o llamadas a herramientas)
        if message.role == Role.ASSISTANT:
            msg: dict[str, Any] = {
                "role": "assistant",
                "content": message.content or None,
            }
            if message.tool_calls:
                msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            # OpenAI exige arguments serializado como string JSON
                            "arguments": json.dumps(tc.args, ensure_ascii=False),
                        },
                    }
                    for tc in message.tool_calls
                ]
            return msg

        # Caso 4: Mensaje de usuario (texto plano o lista multimodal)
        if not message.attachments:
            return {
                "role": "user",
                "content": message.content,
            }

        content_parts: list[dict[str, Any]] = []
        if message.content:
            content_parts.append({"type": "text", "text": message.content})

        for attachment in message.attachments:
            content_parts.append(self._attachment_to_part(attachment))

        return {
            "role": "user",
            "content": content_parts,
        }

    def _json_to_message(self, data: dict[str, Any]) -> Message:
        choices = data.get("choices") or []
        if not choices:
            raise ResponseError(f"Respuesta sin 'choices': {data}")

        choice = choices[0]
        finish_reason = choice.get("finish_reason")

        if finish_reason == "length":
            raise TokenLimitReached()

        if finish_reason not in ("stop", "tool_calls", "function_call", None):
            raise ResponseError(
                f"API call terminated unexpectedly (finish_reason={finish_reason}): {data}"
            )

        raw_message = choice.get("message") or {}
        content = raw_message.get("content") or ""
        tool_calls: list[ToolCall] = []

        for tc in raw_message.get("tool_calls") or []:
            func = tc.get("function") or {}
            raw_args = func.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError as exc:
                raise ResponseError(
                    f"Argumentos JSON inválidos en tool_call '{func.get('name')}': {raw_args}"
                ) from exc

            tool_calls.append(
                ToolCall(
                    id=tc["id"],
                    name=func["name"],
                    args=args,
                )
            )

        return Message(
            role=Role.ASSISTANT,
            content=content,
            tool_calls=tool_calls,
        )

    async def generate(self, messages: list[Message], tools=None) -> Message:
        payload_messages: list[dict[str, Any]] = []

        has_system = bool(messages) and messages[0].role == Role.SYSTEM
        if self.system_instruction and not has_system:
            payload_messages.append(
                {"role": "system", "content": self.system_instruction}
            )

        for m in messages:
            payload_messages.append(self._message_to_openai(m))

        payload: dict[str, Any] = {
            "model": self.model.value,
            "messages": payload_messages,
            "max_completion_tokens": self.max_completion_tokens,
        }

        if tools:
            payload["tools"] = self._format_tools(tools)

        # Solo añadimos opcionales si tienen valor (SambaNova rechaza campos desconocidos/inválidos con 400)
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                response = await client.post(
                    self.url, headers=self.headers, json=payload
                )
            except httpx.TimeoutException as exc:
                raise TimeoutException(
                    f"Timeout esperando respuesta de {self.model.value}"
                ) from exc
            except httpx.RequestError as exc:
                raise ProviderUnavailableError(
                    f"Error de red contactando a {self.model.value}: {exc}"
                ) from exc

        if response.is_error:
            logger.error(
                "Detalle del error de %s (%s): %s",
                self.model.value,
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
                if "tool_use_failed" in body or "tool call validation failed" in body:
                    raise ResponseError(response.text)
                raise BadRequestError(response.text)

            if status in (401, 403):
                raise AuthError(f"Error de autenticación ({status}): {response.text}")

            # 402 (cuota/crédito gratis agotado), 404 (modelo retirado), 429 (rate limit) y 5xx
            if status in (402, 404, 429) or status >= 500:
                raise ProviderUnavailableError(
                    f"Proveedor no disponible ({status}): {response.text}"
                )
            if status == 413:
                raise ContextWindowExceededError(response.text)

            raise BadRequestError(f"Error HTTP {status}: {response.text}")

        try:
            data = response.json()
        except ValueError as exc:
            raise ResponseError(
                f"Respuesta no es JSON válido de {self.model.value}: {response.text}"
            ) from exc

        return self._json_to_message(data)
