import html
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from ddgs import DDGS  # Para la busqueda en internet


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., Any]


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SANDBOX_DIR = Path("./sandbox")


def ejecutar_bash(script: str, timeout: int = 10) -> str:
    """Ejecuta un script de Bash aislado en ./sandbox usando bubblewrap."""
    bwrap = shutil.which("bwrap")
    if bwrap is None:
        return (
            "Error: 'bubblewrap' (bwrap) no está instalado. "
            "Es necesario para aislar la ejecución en ./sandbox."
        )

    sandbox_dir = SANDBOX_DIR.resolve()
    sandbox_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        bwrap,
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
        "--setenv",
        "PATH",
        "/usr/local/bin:/usr/bin:/bin",
        "--setenv",
        "HOME",
        "/sandbox",
        "--setenv",
        "TERM",
        "dumb",
        "--setenv",
        "LANG",
        "C.UTF-8",
        "--ro-bind",
        "/usr",
        "/usr",
    ]

    # Maneja tanto distros con /bin -> usr/bin como separadas
    for ruta in ("/bin", "/lib", "/lib64"):
        path = Path(ruta)
        if path.is_symlink():
            cmd.extend(["--symlink", os.readlink(path), ruta])
        elif path.exists():
            cmd.extend(["--ro-bind", ruta, ruta])

    cmd.extend(
        [
            "--ro-bind-try",
            "/etc/ld.so.cache",
            "/etc/ld.so.cache",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--bind",
            str(sandbox_dir),
            "/sandbox",
            "--chdir",
            "/sandbox",
            "--",
            "bash",
            "-c",
            script,
        ]
    )

    try:
        proceso = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return f"Error: la ejecución superó el límite de {timeout} segundos."

    partes: list[str] = []
    if proceso.stdout.strip():
        partes.append(f"STDOUT:\n{proceso.stdout.strip()}")
    if proceso.stderr.strip():
        partes.append(f"STDERR:\n{proceso.stderr.strip()}")
    if proceso.returncode != 0:
        partes.append(f"Código de salida: {proceso.returncode}")

    if not partes:
        return "Ejecución completada sin salida."

    salida = "\n\n".join(partes)
    if len(salida) > 8000:
        return salida[:8000] + "\n...[salida recortada]"
    return salida


def leer_web(url: str, max_chars: int = 6000, offset: int = 0) -> str:
    """Descarga el contenido en texto plano de una URL (truncado)."""
    if not url.startswith(("http://", "https://")):
        return "Error: la URL debe empezar por http:// o https://."

    try:
        resp = httpx.get(
            url,
            follow_redirects=True,
            timeout=10.0,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        return f"No se pudo leer la URL: {exc}"

    texto = resp.text
    if "html" in resp.headers.get("content-type", "").lower():
        texto = re.sub(r"(?is)<!--.*?-->", " ", texto)
        texto = re.sub(
            r"(?is)<(script|style|nav|header|footer|aside|svg|noscript)\b.*?>.*?</\1>",
            " ",
            texto,
        )
        texto = re.sub(r"<[^>]+>", " ", texto)
        texto = html.unescape(texto)
        texto = re.sub(r"\s+", " ", texto)

    texto = texto.strip()
    total = len(texto)

    offset = max(offset, 0)
    if offset >= total:
        return f"Offset ({offset}) fuera de rango: el documento solo tiene {total} caracteres."

    fin = min(offset + max_chars, total)
    trozo = texto[offset:fin]

    if fin < total:
        trozo += (
            f"\n...[recortado: chars {offset}-{fin} de {total}. "
            f"Llama de nuevo con offset={fin} para leer más]"
        )
    return trozo


def buscar_internet(query: str, max_results: int = 5) -> str:
    try:
        resultados = list(DDGS().text(query, max_results=max_results))
    except Exception:
        return f"No se han encontrado resultados para: {query}"

    if not resultados:
        return f"No se encontraron resultados para: {query}"

    bloques = []

    for i, r in enumerate(resultados, start=1):
        titulo = r.get("title", "Sin titulo")
        url = r.get("href", "")
        resumen = r.get("body", "")
        bloques.append(f"{i}, {titulo}\n  URL: {url}\n  Resumen: {resumen}")

    return "\n\n".join(bloques)


def ejecutar_python(code: str, timeout: int = 10) -> str:
    """Ejecuta código Python en un subproceso y devuelve stdout y stderr en texto plano."""
    try:
        proceso = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return f"Error: la ejecución superó el límite de {timeout} segundos."

    partes: list[str] = []
    if proceso.stdout.strip():
        partes.append(f"STDOUT:\n{proceso.stdout.strip()}")
    if proceso.stderr.strip():
        partes.append(f"STDERR:\n{proceso.stderr.strip()}")
    if proceso.returncode != 0:
        partes.append(f"Código de salida: {proceso.returncode}")

    if not partes:
        return "Ejecución completada sin salida (usa print() para mostrar resultados)."

    salida = "\n\n".join(partes)
    if len(salida) > 8000:
        return salida[:8000] + "\n...[salida recortada]"
    return salida


TOOLS: dict[str, Tool] = {
    "buscar_internet": Tool(
        name="buscar_internet",
        description=(
            "Busca información actualizada en internet a partir de una consulta de texto "
            "(parámetro obligatorio 'query'). Solo devuelve títulos, URLs y resúmenes: "
            "no puede abrir enlaces, leer páginas completas ni paginar por 'id' o 'cursor'."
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
    ),
    "ejecutar_python": Tool(
        name="ejecutar_python",
        description=(
            "Ejecuta un programa en Python y devuelve la salida estándar (stdout) "
            "y los errores (stderr). Úsala para cálculos exactos, comprobar lógica "
            "o procesar datos. Usa siempre print() para mostrar los resultados."
        ),
        parameters={
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": (
                        "Código Python completo y ejecutable. "
                        "Incluye print() para imprimir los resultados."
                    ),
                },
            },
            "required": ["code"],
        },
        func=ejecutar_python,
    ),
    "ejecutar_bash": Tool(
        name="ejecutar_bash",
        description=(
            "Ejecuta comandos o un script de Bash dentro de un entorno aislado "
            "cuyo único directorio persistente de lectura y escritura es '/sandbox'. "
            "No puede leer ni modificar archivos fuera de '/sandbox' ni acceder a internet. "
            "Devuelve la salida estándar (stdout), los errores (stderr) y el código de salida."
        ),
        parameters={
            "type": "object",
            "properties": {
                "script": {
                    "type": "string",
                    "description": (
                        "Comando o script de Bash completo a ejecutar dentro de '/sandbox'."
                    ),
                },
            },
            "required": ["script"],
        },
        func=ejecutar_bash,
    ),
    "leer_web": Tool(
        name="leer_web",
        description=(
            "Devuelve el texto plano de una URL (truncado). "
            "Para READMEs de GitHub usa raw.githubusercontent.com/<usuario>/<repo>/HEAD/README.md."
        ),
        parameters={
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "URL completa (http:// o https://).",
                },
                "offset": {
                    "type": "integer",
                    "description": "Carácter desde el que empezar a leer (por defecto 0).",
                },
            },
            "required": ["url"],
        },
        func=leer_web,
    ),
}
