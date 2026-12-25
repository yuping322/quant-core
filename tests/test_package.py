import importlib.metadata
import subprocess
import sys

import quant_core


def test_package_imports() -> None:
    assert quant_core.__name__ == "quant_core"
    assert quant_core.__version__ == importlib.metadata.version("quant-core")


def test_root_import_does_not_load_oracle_dependencies() -> None:
    script = """
import sys
import quant_core
assert quant_core.__name__ == "quant_core"
for name in ("scipy", "statsmodels", "talib"):
    assert name not in sys.modules, name
"""
    subprocess.run([sys.executable, "-c", script], check=True)
