"""Allow `python -m multimodal_rag_lab` to invoke the same CLI as the console script."""

from .cli import main


if __name__ == "__main__":
    main()
