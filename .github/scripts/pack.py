#!/usr/bin/env python3
"""Packs the release: the official Windows programs, the patched server around them, and sd-server.

Basalt's own tools/package_release.py makes the archive, from the patched source with the official .exe files in its
bin folder, so its layout stays upstream's. sd-server and its licenses are added to it.
"""
import argparse
import subprocess
import sys
import zipfile
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True)
    for name in ("source", "official", "sd", "out"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    a = ap.parse_args()
    top = f"basalt-{a.tag}-windows-x64/"

    with zipfile.ZipFile(a.official) as z:
        official = {n.removeprefix(top) for n in z.namelist() if not n.endswith("/")}
        programs = sorted(n for n in official if n.startswith("bin/"))
        (a.source / "bin").mkdir(exist_ok=True)
        for name in programs:
            (a.source / "bin" / Path(name).name).write_bytes(z.read(top + name))
    print("official programs:", ", ".join(programs))

    subprocess.run([sys.executable, str(a.source / "tools/package_release.py"), "--tag", a.tag, "--platform", "windows-x64",
                    "--root", str(a.source), "--out", str(a.out)], check=True)
    archive = a.out / f"{top[:-1]}.zip"
    with zipfile.ZipFile(archive, "a", zipfile.ZIP_DEFLATED) as z:
        packed = {n.removeprefix(top) for n in z.namelist()}
        missing = sorted(official - packed)
        if missing:
            sys.exit(f"pack: the official archive has files this one lacks: {', '.join(missing)}")
        for path in sorted(p for p in a.sd.rglob("*") if p.is_file()):
            z.write(path, top + path.relative_to(a.sd).as_posix())
        added = sorted({n.removeprefix(top) for n in z.namelist()} - official)
    print("not in the official archive:", *added, sep="\n  ")
    if "bin/sd-server.exe" not in added:
        sys.exit("pack: no bin/sd-server.exe")
    return 0


if __name__ == "__main__":
    sys.exit(main())
