import asyncio

from dotenv import load_dotenv

from src.dataObjects.message import Message, Role
from src.exceptions.ownexceptions import BadRequestError, TokenLimitReached
from src.providers.geminiprovider import GeminiHydrogenProvider
from src.providers.openaiprovider import ModelName, OpenAIProvider

load_dotenv()


async def main():
    print("Creando los distintos proveedores")
    router = OpenAIProvider(ModelName.GROQ_ROUTER)
    fast = OpenAIProvider(ModelName.GROQ_FAST)
    fast_text = OpenAIProvider(ModelName.GROQ_FAST_TEXT)
    gemini = GeminiHydrogenProvider()
    # fallback = OpenAIProvider(ModelName.SAMBA_FALLBACK)
    # fallback_multi = OpenAIProvider(ModelName.SAMBA_FALLBACK_MULTIMODAL)

    listProveedores = [router, fast, fast_text, gemini]

    print("Creando un mensaje nuevo")
    inputMsg = Message(
        role=Role.USER,
        content="Explicame de forma sencilla la teoría de Hackman y Oldham, en menos de 2 o 3 lineas de texto",
    )
    listMsg = [inputMsg]
    for i, model in enumerate(listProveedores):
        print(f"Preguntando a {i}")
        msg = Message(role=Role.SYSTEM, content="a")
        try:
            msg = await model.generate(listMsg, [])
        except TokenLimitReached as e:
            print(e)
        except BadRequestError as b:
            print(b)
        print(f"Respuesta obtenida por parte de {i}")
        print(msg.content)


if __name__ == "__main__":
    asyncio.run(main())
