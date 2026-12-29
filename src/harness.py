import hashlib
import time

from src.dataObjects.message import Message, Role, ToolCall
from src.dataObjects.tools import TOOLS, Tool
from src.exceptions.ownexceptions import (
    BadRequestError,
    ContextWindowExceededError,
    NoMoreProvidersError,
    TokenLimitReached,
)
from src.memory.history import ConversationHistory
from src.router.router import LLMRouter

MAX_TOOL_RESULT_CHARS = 4_000


class Harness:
    def __init__(
        self,
        router: LLMRouter,
        tools: dict[str, Tool] | None = None,
        max_steps: int = 20,
    ) -> None:
        self.router = router
        self.tools = tools if tools is not None else TOOLS
        self.max_steps = max_steps
        self.history = ConversationHistory()
        self.last_message = time.monotonic()
        self.erase_threshold = 30 * 60

    def _run_tool(self, tc: ToolCall) -> str:
        tool = self.tools.get(tc.name)
        if tool is None:
            return f"Error: la herramienta '{tc.name}' no existe."
        try:
            result = str(tool.func(**tc.args))
        except Exception as exc:
            return f"Error ejecutando '{tc.name}': {exc}"

        if len(result) > MAX_TOOL_RESULT_CHARS:
            return result[:MAX_TOOL_RESULT_CHARS] + "\n...[resultado recortado]"
        return result

    async def execute(self, message: Message) -> Message:
        if time.monotonic() - self.last_message > self.erase_threshold:
            self.history.clear()
        self.last_message = time.monotonic()

        if message.char_count > self.history.MAX_CHARS:
            return Message(
                role=Role.ASSISTANT,
                content="El mensaje es demasiado largo para procesarlo. Acórtalo y vuelve a intentarlo.",
            )

        working_messages = [*self.history.getHistory(), message]
        tool_specs = list(self.tools.values())

        providers = await self.router.plan(working_messages)
        paginas_vistas: dict[str, str] = {}

        for _ in range(self.max_steps):
            try:
                response = await self.router.generate(
                    working_messages, tool_specs, providers
                )
            except NoMoreProvidersError as exc:
                print(f"[Harness] {exc}")
                if isinstance(exc.__cause__, ContextWindowExceededError):
                    return Message(
                        role=Role.ASSISTANT,
                        content="El contexto acumulado es demasiado grande. Limpia el historial o acorta el mensaje.",
                    )
                return Message(
                    role=Role.ASSISTANT,
                    content="No hay proveedores disponibles ahora mismo. Inténtalo en un momento.",
                )
            except TokenLimitReached:
                return Message(
                    role=Role.ASSISTANT,
                    content="La respuesta se cortó por alcanzar el límite de tokens.",
                )
            except BadRequestError:
                raise

            working_messages.append(response)

            if not response.tool_calls:
                if not response.content.strip():
                    return Message(
                        role=Role.ASSISTANT,
                        content="El modelo devolvió una respuesta vacía.",
                    )
                try:
                    self.history.addMessage(message)
                    self.history.addMessage(response)
                except ContextWindowExceededError:
                    return Message(
                        role=Role.ASSISTANT,
                        content="La respuesta final es demasiado larga para guardarse en el historial.",
                    )
                return response

            for tc in response.tool_calls:
                result = self._run_tool(tc)
                if tc.name == "leer_web" and not result.startswith(
                    ("Error", "No se pudo")
                ):
                    huella = hashlib.sha256(result.encode("utf-8")).hexdigest() # Para ahorrar memoria
                    url_actual = str(tc.args.get("url", ""))
                    if huella in paginas_vistas:
                        result = (
                            f"Contenido idéntico al que ya leíste en {paginas_vistas[huella]}. "
                            "No repitas esta lectura; usa otro offset o cambia de fuente."
                        )
                    else:
                        paginas_vistas[huella] = url_actual
                working_messages.append(
                    Message(role=Role.TOOL, content=result, tool_id=tc.id)
                )

        return Message(
            role=Role.ASSISTANT,
            content="He alcanzado el límite de pasos sin llegar a una respuesta final.",
        )
