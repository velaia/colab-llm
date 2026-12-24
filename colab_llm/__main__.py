"""Allow running via `python3 -m colab_llm`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
