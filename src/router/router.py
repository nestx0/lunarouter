import asyncio
import logging
import time
from collections.abc import Callable

from src.dataObjects.listmanager import ListManager
from src.dataObjects.message import Message, Role
from src.exceptions.ownexceptions import (
    AuthError,
    BadRequestError,
    ContextWindowExceededError,
    LunaError,
    NoMoreProvidersError,
    ProviderUnavailableError,
    ResponseError,
    TimeoutException,
    TokenLimitReached,
    UnsupportedFormatError,
)
from src.providers.baseprovider import BaseLLMProvider

logger = logging.getLogger(__name__)

ROUTER_SYSTEM_PROMPT = (
    "Clasifica la petición del usuario según su dificultad. "
    "Responde únicamente con 'SIMPLE' (preguntas directas, resúmenes cortos, "
    "tareas mecánicas) o 'COMPLEX' (razonamiento profundo, código complejo, "
    "análisis largo). No añadas explicaciones. Di COMPLEX cuando sea realmente "
    "necesario, para la mayoria de cosas usa SIMPLE"
)


class LLMRouter(BaseLLMProvider):
    """
    Actúa como un proveedor más, pero por debajo elige qué modelos probar
    y salta al siguiente si alguno falla.
    """

    def __init__(
        self,
        max_retries: int = 1,
        cooldown: int = 20,
        emit: Callable[[dict], None] | None = None,
    ) -> None:
        self.max_retries = max_retries
        self.cooldown = cooldown
        self._cooldowns: dict[BaseLLMProvider, float] = {}
        self._emit_cb: Callable[[dict], None] = emit or (lambda _event: None)

    def set_emit(self, emit: Callable[[dict], None] | None) -> None:
        self._emit_cb = emit or (lambda _event: None)

    def _emit(self, kind: str, text: str) -> None:
        self._emit_cb({"kind": kind, "text": text})

    def _is_in_cooldown(self, provider: BaseLLMProvider) -> bool:
        return time.monotonic() < self._cooldowns.get(provider, 0.0)

    def _mark_cooldown(self, provider: BaseLLMProvider) -> None:
        self._cooldowns[provider] = time.monotonic() + self.cooldown

    def _analyze_attachments(self, messages: list[Message]) -> tuple[bool, bool]:
        """Devuelve (tiene_imagen, tiene_audio_o_pdf)."""
        has_image = False
        has_audio_or_pdf = False

        for m in messages:
            for a in m.attachments:
                mime = a.mime_type.lower()
                if (
                    a.type in ("audio", "file")
                    or mime.startswith("audio/")
                    or mime == "application/pdf"
                ):
                    has_audio_or_pdf = True
                else:
                    has_image = True

        return has_image, has_audio_or_pdf

    async def _is_complex(self, messages: list[Message]) -> bool:
        if len(messages) > 6:
            return True

        # Cogemos solo el último mensaje del usuario para clasificarlo
        last_user_text = next(
            (
                m.content
                for m in reversed(messages)
                if m.role == Role.USER and m.content
            ),
            "",
        )
        if not last_user_text or self._is_in_cooldown(ListManager.router):
            return False

        prompt = [
            Message(role=Role.SYSTEM, content=ROUTER_SYSTEM_PROMPT),
            Message(role=Role.USER, content=last_user_text),
        ]

        try:
            verdict = await ListManager.router.generate(prompt)
            return "COMPLEX" in verdict.content.strip().upper()
        except LunaError:
            self._mark_cooldown(ListManager.router)
            return False

    def _select_providers(
        self, is_complex: bool, has_image: bool, has_audio_or_pdf: bool
    ) -> list[BaseLLMProvider]:
        if has_audio_or_pdf:
            self._emit("status", "Seleccionando Gemini...")
            return [ListManager.gemini]

        if has_image:
            if is_complex:
                self._emit("status", "Seleccionando orden de tarea compleja multimodal")
                return ListManager.getMultimodalComplexList()
            self._emit("status", "Seleccionando orden de tarea simple multimodal")
            return ListManager.getMultimodalSimpleList()

        if is_complex:
            self._emit("status", "Seleccionando orden de tarea compleja")
            return ListManager.getComplexList()
        self._emit("status", "Seleccionando orden de tarea simple")
        return ListManager.getSimpleList()

    async def _call_with_fallback(
        self,
        providers: list[BaseLLMProvider],
        messages: list[Message],
        tools=None,
    ) -> Message:
        last_error: LunaError | None = None

        for provider in providers:
            self._emit("status", f"Usando {provider.name}")
            if self._is_in_cooldown(provider):
                self._emit("status", f"{provider.name} está en cooldown")
                continue

            for attempt in range(self.max_retries + 1):
                try:
                    return await provider.generate(messages, tools)

                except TimeoutException as exc:
                    last_error = exc
                    logger.warning(
                        "[ROUTER] %s dio timeout (%s). Poniendo en cooldown...",
                        provider.name,
                        exc,
                    )
                    self._emit(
                        "error",
                        f"[ROUTER] {provider.name} dio timeout. Poniendo en cooldown...",
                    )
                    self._mark_cooldown(provider)
                    break

                except ProviderUnavailableError as exc:
                    last_error = exc
                    if attempt < self.max_retries:
                        logger.warning(
                            "[ROUTER] Hubo un error en %s, reintentando. Error: %s",
                            provider.name,
                            exc,
                        )
                        self._emit(
                            "error",
                            f"[ROUTER] Error en {provider.name}, reintentando en 60s...",
                        )
                        await asyncio.sleep(60)
                        continue
                    logger.warning(
                        "[ROUTER] %s no disponible (%s). Poniendo en cooldown...",
                        provider.name,
                        exc,
                    )
                    self._emit("error", f"Poniendo a {provider.name} en cooldown...")
                    self._mark_cooldown(provider)
                    break

                except AuthError as exc:
                    last_error = exc
                    logger.error(
                        "[ROUTER] Error de autenticación en %s: %s",
                        provider.name,
                        exc,
                    )
                    self._emit(
                        "error",
                        f"Error de autenticación en {provider.name}. Poniendo en cooldown...",
                    )
                    self._mark_cooldown(provider)
                    break

                except (
                    ResponseError,
                    UnsupportedFormatError,
                    ContextWindowExceededError,
                ) as exc:
                    last_error = exc
                    break

                except (BadRequestError, TokenLimitReached):
                    raise

                except LunaError as exc:
                    last_error = exc
                    break

        if last_error is None:
            raise NoMoreProvidersError("Todos los proveedores están en cooldown.")
        raise NoMoreProvidersError(
            f"Ningún proveedor pudo responder. Último error: {last_error}"
        ) from last_error

    async def plan(
        self, messages: list[Message]
    ) -> list[BaseLLMProvider]:  # Para que no se llame varias veces al seleccionador
        has_image, has_audio_or_pdf = self._analyze_attachments(messages)
        if has_audio_or_pdf:
            self._emit("status", "Se han detectado audios o pdfs")
            return self._select_providers(False, has_image, True)

        is_complex = await self._is_complex(messages)
        return self._select_providers(is_complex, has_image, False)

    async def generate(
        self,
        messages: list[Message],
        tools=None,
        providers: list[BaseLLMProvider] | None = None,
    ) -> Message:
        if providers is None:
            providers = await self.plan(messages)
        return await self._call_with_fallback(providers, messages, tools)
