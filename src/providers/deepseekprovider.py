import json
import os
from typing import Any

import httpx
from dotenv import load_dotenv

from src.dataObjects.message import Message, Role, ToolCall
from src.exceptions.ownexceptions import BadRequestError, TokenLimitReached
from src.providers.baseprovider import BaseLLMProvider

load_dotenv()

class DeepseekProvidor(BaseLLMProvider):
    URL = "https://api.deepseek.com/chat/completions"
    API_KEY = os.getenv("DEEPSEEK_KEY")

    def __init__(self) -> None:
        self.system_prompt = "Eres un pez" # Ya cambiaremos
        if not self.API_KEY:
            raise ValueError("Se necesita un api key")

        self.payload = {
            "model": "deepseek-flash",
            "thinking" : {"type": "disabled"},
            "temperature": 0.4,
            "max_tokens": 1024,
        }

        # formato: Authorization: Bearer KEY
        self.headers = {"Authorization": f"Bearer {self.API_KEY}"}


    def _message_to_dict(self, message: Message) -> dict:

        # Es un resultado del tool
        if message.tool_id is not None:
            return {
                "rola": "tool",
                "tool_call_id": message.tool_id,
                "content": message.content
            }

        # Si es un texto normal
        role = "user" if message.role == Role.USER else "assistant"
        result = {"role": role, "content": self._build_content(message)}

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
        for x in message.attachments:
            if not x.mime_type.startswith("image/"):
                continue # Parece que solo acepta imagen, no se si asi funciona o no 
            
            parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:{x.mime_type};base64,{x.data}"},
                # Ejemplo: "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="},
            }) # Esto puede haber problema, denpende de como el el a.data, si es de base 64 funciona bien si es de byte original explota

        if message.content:
            parts.append({
                "type": "text",
                "text": message.content
                })

        return parts

    def _json_to_message(self, data: dict) -> Message:
        choice = data["choices"][0]
        reason = choice["finish_reason"]

        if reason == "length":
            raise TokenLimitReached()
        if reason not in ("stop", "tool_calls"):
            raise BadRequestError(f"Respuesta no valida (finish_reason={reason})")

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

    async def generate(self, messages: list[Message], tools) -> Message:
        history = [{"role": "system", "content": self.system_prompt}]
        for m in messages:
            history.append(self._message_to_dict(m))

        payload = {**self.payload, "messages": history}
        if tools:
            payload["tools"] = tools

        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(self.URL, headers=self.headers, json=payload)
            if response.is_error:
                print("Detalle del error de DeepSeek:", response.text)
            response.raise_for_status()

        return self._json_to_message(response.json())