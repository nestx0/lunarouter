import asyncio
import base64
import mimetypes
from pathlib import Path

from dotenv import load_dotenv

from src.dataObjects.message import Attachment, Message, Role
from src.exceptions.ownexceptions import TokenLimitReached
from src.providers.geminiprovider import GeminiHydrogenProvider

load_dotenv()

IMAGE_PATH = Path("/path/to/your/image.jpg")


async def main():
    print("Creando el proveedor")
    g = GeminiHydrogenProvider()
    print("Creando un mensaje nuevo")
    mime_type, _ = mimetypes.guess_type(IMAGE_PATH.name)
    if not mime_type or not mime_type.startswith("image/"):
        raise ValueError(f"No se reconoce el tipo de imagen: {IMAGE_PATH}")
    attachment = Attachment(
        file_path=str(IMAGE_PATH),
        type="image",
        data=base64.b64encode(IMAGE_PATH.read_bytes()).decode("ascii"),
        mime_type=mime_type,
    )
    inputMsg = Message(
        role=Role.USER,
        content=input("Pregunta sobre la imagen: "),
        attachments=[attachment],
    )
    listMsg = [inputMsg]
    print("Preguntando a Gemini")
    msg = Message(role=Role.SYSTEM, content="a")
    try:
        msg = await g.generate(listMsg, [])
    except TokenLimitReached as e:
        print(e)
    print("Respuesta obtenida")
    print(msg.content)


if __name__ == "__main__":
    asyncio.run(main())
