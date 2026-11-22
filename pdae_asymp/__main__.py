"""Allow running via `python -m pdae_asymp`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
