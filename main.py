#!/usr/bin/env python3
"""Ponto de entrada direto para execução do sistema Mega Quant."""

from __future__ import annotations

import sys
from pathlib import Path

# Permite executar `python mega_quant.py` sem precisar instalar previamente no ambiente global
ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mega_quant.cli.app import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
