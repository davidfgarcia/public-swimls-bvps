"""Put the public-hermite-birkhoff submodule (hbmls >= v0.2.1) on the path."""
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1] / "external" / "public-hermite-birkhoff" / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

MISSING = ("swimls_bvp needs the public-hermite-birkhoff submodule (hbmls >= v0.2.1): "
           "run `git submodule update --init` in the public-swimls-bvps checkout")
