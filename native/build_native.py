"""Build script for the zero-dependency C++20 + OpenMP native engine (~1s compile)."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

NATIVE_DIR = Path(__file__).resolve().parent
SRC_FILE = NATIVE_DIR / "birkhoff_native.cpp"


def library_filename() -> str:
    sys_name = platform.system().lower()
    if sys_name == "windows":
        return "libbirkhoff_native.dll"
    if sys_name == "darwin":
        return "libbirkhoff_native.dylib"
    return "libbirkhoff_native.so"


def build_native(force: bool = False) -> Path:
    out_lib = NATIVE_DIR / library_filename()
    if out_lib.exists() and not force:
        if out_lib.stat().st_mtime >= SRC_FILE.stat().st_mtime:
            print(f"[native] Up to date: {out_lib}")
            return out_lib

    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        raise RuntimeError("No C++20 compiler (g++ or clang++) found on PATH.")

    sys_name = platform.system().lower()
    cmd = [
        compiler,
        "-O3",
        "-std=c++20",
        "-shared",
        str(SRC_FILE),
        "-o",
        str(out_lib),
    ]
    if sys_name != "windows":
        cmd.insert(3, "-fPIC")
    if sys_name == "windows":
        # Static libstdc++/libgcc/libgomp linkage avoids missing runtime DLL issues on Windows
        cmd.extend(["-fopenmp", "-static-libgcc", "-static-libstdc++", "-Wl,-Bstatic", "-lgomp", "-lpthread", "-Wl,-Bdynamic"])
    elif sys_name == "darwin":
        # Apple clang may lack OpenMP; build cleanly without -fopenmp if clang++
        if "g++" in Path(compiler).name:
            cmd.append("-fopenmp")
    else:
        cmd.append("-fopenmp")

    # Add -march=native on non-CI local builds for AVX2/AVX-512 SIMD
    if os.environ.get("BI_PORTABLE_BUILD", "0") != "1":
        cmd.append("-march=native")

    print(f"[native] Compiling: {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 and sys_name == "windows":
        # Retry with dynamic OpenMP if static libgomp isn't bundled in this MinGW toolchain
        cmd_fallback = [
            compiler,
            "-O3",
            "-std=c++20",
            "-fopenmp",
            "-shared",
            str(SRC_FILE),
            "-o",
            str(out_lib),
        ]
        print(f"[native] Retrying with dynamic OpenMP: {' '.join(cmd_fallback)}")
        proc = subprocess.run(cmd_fallback, capture_output=True, text=True)

    if proc.returncode != 0:
        raise RuntimeError(f"C++20 compilation failed:\n{proc.stderr}")

    print(f"[native] Built successfully: {out_lib}")
    return out_lib


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Birkhoff-Loop C++20 + OpenMP native library.")
    parser.add_argument("--force", action="store_true", help="Force rebuild even if up to date.")
    args = parser.parse_args()
    build_native(force=args.force)


if __name__ == "__main__":
    main()
