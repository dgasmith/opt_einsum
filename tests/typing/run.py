"""Build and type-check a wheel in an isolated downstream environment."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    # Neither the interpreter nor mypy should resolve the source checkout.
    for name in ("PYTHONPATH", "MYPYPATH", "VIRTUAL_ENV"):
        env.pop(name, None)

    with TemporaryDirectory(prefix="opt-einsum-typing-") as directory:
        consumer = Path(directory)
        subprocess.run(["uv", "build", "--wheel", "--out-dir", str(consumer)], cwd=root, env=env, check=True)
        (wheel,) = consumer.glob("*.whl")
        shutil.copy(root / "tests/typing/check_typing.py", consumer)
        shutil.copy(root / "tests/typing/mypy.ini", consumer)
        command = [
            "uv",
            "run",
            "--isolated",
            "--no-project",
            "--python",
            sys.executable,
            "--with",
            f"opt_einsum[numpy,lint] @ {wheel.as_uri()}",
        ]
        subprocess.run([*command, "python", "check_typing.py"], cwd=consumer, env=env, check=True)
        subprocess.run(
            [*command, "mypy", "--config-file", "mypy.ini", "check_typing.py"],
            cwd=consumer,
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
