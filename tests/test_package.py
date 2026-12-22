import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import quant_core


def test_package_imports() -> None:
    assert quant_core.__name__ == "quant_core"
    assert quant_core.__version__ == version("quant-core")


def test_root_import_does_not_load_heavy_optional_dependencies() -> None:
    script = "\n".join(
        (
            "import sys",
            "import quant_core",
            "heavy = ('scipy', 'statsmodels', 'talib')",
            "loaded = [name for name in heavy if name in sys.modules]",
            "assert not loaded, f'root import loaded heavy dependencies: {loaded}'",
        )
    )
    env = os.environ.copy()
    source_root = str(Path(quant_core.__file__).resolve().parents[1])
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join(part for part in (source_root, existing_pythonpath) if part)

    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr or result.stdout
