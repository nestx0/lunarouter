from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ddgs import DDGS  # Para la busqueda en internet


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., Any]


def buscar_internet(query: str, max_results: int = 5) -> str:
    resultados = list(DDGS().text(query, max_results=max_results))

    if not resultados:
        return f"No se encontraron resultados para: {query}"

    bloques = []

    for i, r in enumerate(resultados, start=1):
        titulo = r.get("title", "Sin titulo")
        url = r.get("href", "")
        resumen = r.get("body", "")
        bloques.append(f"{i}, {titulo}\n  URL: {url}\n  Resumen: {resumen}")

    return "\n\n".join(bloques)


TOOLS: dict[str, Tool] = {
    "buscar_internet": Tool(
        name="buscar_internet",
        description=(
            "Busca informacion actualizada en internet. Úsala cuando necesites "
            "datos recientes, noticias, hechos que no conozcas o verificar algo"
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Consulta corta y concreta de búsqueda",
                },
            },
            "required": ["query"],
        },
        func=buscar_internet,
    )
}
