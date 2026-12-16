"""PyInstaller entry point for the standalone churnpulse executable."""

from churnpulse.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
