"""Windows-only Hadoop native shim setup for local PySpark.

WHY this exists:
    PySpark bundles the Hadoop client, and on Windows Hadoop's filesystem layer calls
    into native code (`hadoop.dll` / `winutils.exe`) even for *reading local files*.
    Without them Spark throws `UnsatisfiedLinkError: NativeIO$Windows.access0` on the
    very first CSV listing. The fix is to provide these two binaries and point
    HADOOP_HOME at them BEFORE the JVM starts.

To keep the example self-contained and reproducible we download the binaries once into
a local `.hadoop/bin/` (cache check, skipped on subsequent runs) matching the Hadoop
version PySpark ships. On Linux/macOS this module is a no-op.
"""

from __future__ import annotations

import os
import platform
import sys
import urllib.request
from pathlib import Path

# winutils build compatible with PySpark 3.5's bundled Hadoop 3.3.4 client.
_WINUTILS_HADOOP_VERSION: str = "hadoop-3.3.5"
_BASE_URL: str = (
    f"https://raw.githubusercontent.com/cdarlint/winutils/master/{_WINUTILS_HADOOP_VERSION}/bin"
)
_FILES: tuple[str, ...] = ("winutils.exe", "hadoop.dll")

SCRIPT_DIR: Path = Path(__file__).resolve().parent
HADOOP_HOME: Path = SCRIPT_DIR / ".hadoop"
HADOOP_BIN: Path = HADOOP_HOME / "bin"


def _download(name: str, dest: Path) -> None:
    url = f"{_BASE_URL}/{name}"
    print(f"[winutils_setup] Downloading {name} ...")
    urllib.request.urlretrieve(url, dest)  # noqa: S310 - trusted, pinned URL


def ensure_hadoop_native() -> None:
    """On Windows, ensure winutils/hadoop.dll exist locally and export HADOOP_HOME.

    Idempotent: skips download if the files are already cached. On any failure it
    prints clear manual-fix instructions rather than crashing on an opaque JVM error.
    """
    if platform.system() != "Windows":
        return  # Linux/macOS need no native shim for local files.

    try:
        HADOOP_BIN.mkdir(parents=True, exist_ok=True)
        for name in _FILES:
            dest = HADOOP_BIN / name
            if dest.exists() and dest.stat().st_size > 0:
                continue  # cache hit
            _download(name, dest)
    except Exception as exc:  # noqa: BLE001 - want a friendly message for any failure
        print(
            "[winutils_setup] WARNING: could not download Hadoop native binaries "
            f"({exc}).\n"
            "  Spark local file I/O will likely fail on Windows. Manual fix:\n"
            "    1. Download winutils.exe + hadoop.dll for hadoop-3.3.x from\n"
            "       https://github.com/cdarlint/winutils\n"
            f"    2. Place them in: {HADOOP_BIN}\n"
            "    3. Re-run.",
            file=sys.stderr,
        )
        return

    # Export for the JVM launched by SparkSession, and prepend to PATH so the DLL loads.
    os.environ["HADOOP_HOME"] = str(HADOOP_HOME)
    os.environ["PATH"] = str(HADOOP_BIN) + os.pathsep + os.environ.get("PATH", "")
    print(f"[winutils_setup] HADOOP_HOME set to {HADOOP_HOME}")
