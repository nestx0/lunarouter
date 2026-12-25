import asyncio
from datetime import date

from src.dataObjects.message import Message, Role
from src.exceptions.ownexceptions import LunaError
from src.providers.deepseekprovider import DeepSeekProvider


class DeepSeekSearchTestProvider(DeepSeekProvider):
    def __init__(self) -> None:
        super().__init__()
        self.system_prompt = ""
        self.search_used = False
        self.sources: list[str] = []

    def _json_to_message(self, data: dict) -> Message:
        message = data["choices"][0]["message"]
        self.search_used = any(
            call.get("type") == "deepseek_web_search"
            for step in message.get("server_tool_calls", [])
            for call in step.get("calls", [])
        )
        self.sources = list(
            dict.fromkeys(
                citation.get("url_citation", {}).get("url")
                for citation in message.get("annotations", [])
                if citation.get("type") == "url_citation"
                and citation.get("url_citation", {}).get("url")
            )
        )
        return super()._json_to_message(data)


PROVIDERS = [
    ("DeepSeek", DeepSeekSearchTestProvider),
]


async def test_provider(name: str, provider_class) -> None:
    provider = provider_class()
    today = date.today().isoformat()
    prompt = (
        f"Busca noticia importante sobre Universidad de Granada del cerca del dia {today}, "
        "Si no hay resultados de búsqueda, responde con 'No hay noticias importantes hoy'. No inventes noticias, solo responde con información verificada de fuentes confiables."
    )

    try:
        response = await provider.generate([Message(role=Role.USER, content=prompt)])
    except LunaError as exc:
        print(f"[{name}] Error: {exc}")
        return

    print(f"\n=== {name} ===")
    print(f"Did it actually perform a search? : {'Yes' if provider.search_used else 'No'}")
    if not provider.search_used:
        print("No hay resultados de búsqueda, por lo que no se puede verificar la fuente")
    for source in provider.sources:
        print(f"Source：{source}")
    print(response.content)


async def main() -> None:
    for name, provider_class in PROVIDERS:
        await test_provider(name, provider_class)


if __name__ == "__main__":
    asyncio.run(main())
