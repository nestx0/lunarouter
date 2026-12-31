from .app import run_tui
from .mock_backend import stream_to_router

if __name__ == "__main__":
    run_tui(stream_to_router)
