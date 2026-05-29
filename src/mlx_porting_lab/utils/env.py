import platform


def is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def is_macos() -> bool:
    return platform.system() == "Darwin"


def is_mlx_available() -> bool:
    try:
        import mlx.core  # noqa: F401

        return True
    except ImportError:
        return False


def has_torch() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def has_safetensors() -> bool:
    try:
        import safetensors  # noqa: F401

        return True
    except ImportError:
        return False
