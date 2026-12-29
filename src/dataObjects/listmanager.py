from src.providers.deepseekprovider import DeepSeekProvider
from src.providers.geminiprovider import GeminiProvider
from src.providers.openaiprovider import ModelName, OpenAIProvider


class ListManager:
    router = OpenAIProvider(
        ModelName.GROQ_ROUTER, temperature=0.0, reasoning_effort="low"
    )
    fast = OpenAIProvider(ModelName.GROQ_FAST)
    fast_text = OpenAIProvider(ModelName.GROQ_FAST_TEXT)
    gemini = GeminiProvider()
    deepseek = DeepSeekProvider()
    nvidia_super = OpenAIProvider(ModelName.NVIDIA_SUPER, timeout=250.0)

    # nvidia_ultra = OpenAIProvider(ModelName.NVIDIA_ULTRA, timeout=120.0)
    # El ultra no funicona por ahora
    @classmethod
    def getComplexList(cls):
        return [
            cls.nvidia_super,
            # cls.nvidia_ultra,
            cls.gemini,
            cls.fast_text,
            cls.fast,
            cls.deepseek,
        ]

    @classmethod
    def getMultimodalComplexList(cls):
        return [cls.gemini, cls.nvidia_super, cls.fast]

    @classmethod
    def getSimpleList(cls):
        return [
            cls.nvidia_super,
            # cls.nvidia_ultra,
            cls.fast_text,
            cls.fast,
            cls.gemini,
            cls.deepseek,
        ]

    @classmethod
    def getMultimodalSimpleList(cls):
        return [cls.nvidia_super, cls.fast, cls.gemini]
