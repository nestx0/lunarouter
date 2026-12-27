class LunaError(Exception):
    """Excepción base para todos los errores de la aplicación."""

    default_message: str = "Unexpected error using the API"
    default_code: int = 0

    def __init__(
        self,
        message: str | None = None,
        error_code: int | None = None,
    ) -> None:
        self.message = message or self.default_message
        self.error_code = error_code if error_code is not None else self.default_code
        super().__init__(self.message)

    def __str__(self) -> str:
        return f"[Error {self.error_code}] {self.message}"


class BadRequestError(LunaError):
    """Se lanza cuando la petición no es válida."""

    default_message = "API request is not correct (check payload and headers)"
    default_code = 1


class ContextWindowExceededError(LunaError):
    """Se lanza cuando se supera el límite de tokens del contexto."""

    default_message = "Context window is full"
    default_code = 2


class TokenLimitReached(LunaError):
    default_message = "Not enough tokens to complete the message"
    default_code = 3


class AuthError(LunaError):  # Error para cuando la key no funciona
    default_message = "API KEY NOT FOUND"
    default_code = 4


# Error para cuando se le mandan formatos incompatibles al modelo
class UnsupportedFormatError(LunaError):
    default_message = "Found incompatible file formats"
    default_code = 5


# Error para cuando no hay respuesta del servidor
class TimeoutException(LunaError):
    default_message = "Remote server isn't available"
    default_code = 6


# Error para cuando no hay respuesta o no se sabe por qué terminó
class ResponseError(LunaError):
    default_message = "The model couldn't get an answer or unexpected finish reason"
    default_code = 7


# Para cuando haya un error 503
class ProviderUnavailableError(LunaError):
    default_message = "Provider not responding"
    default_code = 8


class NoMoreProvidersError(LunaError):
    default_message = "No providers available remaining..."
    default_code = 9


class ToolExecutionError(LunaError):
    default_message = "Something went wrong with a tool"
    default_code = 10
