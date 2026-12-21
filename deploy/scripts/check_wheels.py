"""Audit the Linux CPython 3.12 wheel closure, even on a Windows build host.

The lock excludes the existing PyTorch/CUDA image. Only --download uses the
network and only for explicit pins with hashes, never for transitive resolution.
"""
from __future__ import annotations

import argparse
from email import message_from_bytes
from hashlib import file_digest
from pathlib import Path
import platform
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

try:
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from packaging.tags import compatible_tags, cpython_tags
    from packaging.utils import canonicalize_name, parse_wheel_filename
except ImportError:  # clean venv, before the locked packaging wheel is installed
    from pip._vendor.packaging.requirements import Requirement
    from pip._vendor.packaging.specifiers import SpecifierSet
    from pip._vendor.packaging.tags import compatible_tags, cpython_tags
    from pip._vendor.packaging.utils import canonicalize_name, parse_wheel_filename

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = ROOT / "deploy/outputs/linux312"
LOCK = ROOT / "requirements-linux312.txt"
TARGET = dict(python_version="3.12", python_full_version="3.12.3", implementation_name="cpython",
              implementation_version="3.12.3", platform_python_implementation="CPython",
              platform_system="Linux", platform_machine="x86_64", sys_platform="linux",
              os_name="posix", extra="")
PREINSTALLED = {"torch": "2.8.0+cu128"}


def target_tags():
    # Ubuntu 22.04 (glibc 2.35), including older manylinux and stable CPython ABIs.
    platforms = [f"manylinux_2_{v}_x86_64" for v in range(5, 36)]
    platforms.extend(f"manylinux{v}_x86_64" for v in ("1", "2010", "2014"))
    return (set(cpython_tags((3, 12), abis=["cp312"], platforms=platforms)) |
            set(compatible_tags((3, 12), interpreter="cp312", platforms=platforms)))


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def audit(folder: Path) -> tuple[str, str]:
    supported = target_tags()
    inventory = {}
    for path in sorted(folder.glob("*.whl")):
        name, version, _, tags = parse_wheel_filename(path.name)
        if path.is_symlink() or not tags & supported or name in inventory or name in PREINSTALLED:
            raise ValueError(f"Unexpected, duplicate or incompatible wheel {path.name}")
        with ZipFile(path) as wheel:
            [metadata] = [entry for entry in wheel.namelist() if entry.endswith(".dist-info/METADATA")]
            info = message_from_bytes(wheel.read(metadata))
        if canonicalize_name(info["Name"]) != name or info["Version"] != str(version):
            raise ValueError(f"Wheel metadata mismatch {path.name}")
        if TARGET["python_full_version"] not in SpecifierSet(info.get("Requires-Python", "")):
            raise ValueError(f"Requires-Python incompatible with 3.12.3 in {path.name}")
        inventory[name] = (path, str(version), info.get_all("Requires-Dist", []))

    direct = (ROOT / "requirements-autodl.txt").read_text(encoding="utf-8-sig").splitlines()
    pending = [line.partition("#")[0].strip() for line in direct]
    required = set()
    while pending:
        text = pending.pop()
        if not text:
            continue
        req = Requirement(text)
        if req.marker and not req.marker.evaluate(TARGET):
            continue
        name = canonicalize_name(req.name)
        if req.url or req.extras:
            raise ValueError(f"Unexpected URL or optional extra {req}")
        if name in PREINSTALLED:
            if PREINSTALLED[name] not in req.specifier:
                raise ValueError(f"Image does not satisfy {req}")
            continue
        if name not in inventory or inventory[name][1] not in req.specifier:
            raise ValueError(f"Missing or incompatible Linux wheel for {req}")
        if name not in required:
            required.add(name)
            pending.extend(inventory[name][2])

    lock = ["# CPython 3.12 Linux x86_64. Inherits torch 2.8.0+cu128 from the base image."]
    checksums = []
    for name in sorted(required):
        path, version, _ = inventory[name]
        checksum = sha256(path)
        lock.append(f"{name}=={version} --hash=sha256:{checksum}")
        checksums.append(f"{checksum}  {path.name}")
    extras = sorted(inventory.keys() - required)
    if extras:
        print("Not part of Linux install:", ", ".join(extras))
    return "\n".join(lock) + "\n", "\n".join(checksums) + "\n"


def download(folder: Path, lock: Path):
    if (sys.platform, platform.machine(), sys.version_info[:2]) != ("linux", "x86_64", (3, 12)):
        raise ValueError("--download must run on the target Linux x86_64 Python 3.12 host.")
    local = {sha256(path) for path in folder.glob("*.whl")}
    missing = []
    for line in lock.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"([a-z0-9-]+)==[0-9a-z.]+ --hash=sha256:[a-f0-9]{64}", line)
        if not match or match[1].startswith(("torch", "nvidia-", "triton")):
            raise ValueError("Expected only pinned, hashed application packages.")
        if line.rsplit(":", 1)[1] not in local:
            missing.append(line)
    if missing:
        with TemporaryDirectory() as temp:
            targets = Path(temp) / "missing.txt"
            targets.write_text("\n".join(missing) + "\n", encoding="utf-8")
            subprocess.run([sys.executable, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check",
                            "download", "--only-binary=:all:", "--no-deps", "--require-hashes",
                            "-r", str(targets), "--dest", str(folder)], check=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    cli.add_argument("--lock", type=Path, default=LOCK)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true", help="Rebuild the lock on the packaging host")
    group.add_argument("--download", action="store_true", help="Fetch only the locked packages on Linux")
    args = cli.parse_args()
    if args.download:
        download(args.dir, args.lock)
    lock, sums = audit(args.dir)
    manifest = args.dir / "SHA256SUMS"
    if args.write:
        args.lock.write_text(lock, encoding="utf-8", newline="\n")
    elif lock != args.lock.read_text(encoding="utf-8"):
        raise ValueError("Wheel contents differ from the trusted lock. Check versions and SHA256.")
    if args.write or args.download:
        manifest.write_text(sums, encoding="utf-8", newline="\n")
    elif manifest.exists() and manifest.read_text(encoding="utf-8") != sums:
        raise ValueError("SHA256SUMS mismatch.")
    print(f"Verified {len(sums.splitlines())} Linux wheels. Image supplies {PREINSTALLED}.")


if __name__ == "__main__":
    main()
