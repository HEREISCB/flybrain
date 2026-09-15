"""FlyBrain one-click installer. Standard library only; the double-click files in the repo root run it as

    uv run --no-project --python 3.12 install/install.py [--yes] [--cpu] [--dry-run] [--data-dir PATH]

It checks the hardware and says whether FlyBrain will run well (asking before installing when it may not), then sets
up .venv with the right PyTorch build, downloads the three MaleCNS files FlyBrain reads (~1.1 GB, resumable), builds
cache/ and writes the "Start FlyBrain" launcher. Running it again is safe: finished steps are kept, damaged or missing
pieces are redone, a wrong PyTorch build is replaced. Everything is logged to install/install.log.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "install" / "install.log"
CONF = ROOT / "install" / "flybrain.env"
URL = "http://localhost:8765"
PT = "https://download.pytorch.org/whl/"
DATA_FILES = ("body-annotations-male-cns-v1.0-minconf-0.5.feather", "body-neurotransmitters-male-cns-v1.0.feather",
              "connectome-weights-male-cns-v1.0-minconf-0.5.feather")     # all FlyBrain reads at runtime (~1.1 GB)

# Which PyTorch build -- checked 2026-09-15 against https://download.pytorch.org/whl/torch/ (latest torch 2.14.0):
#  * cp312 wheels of 2.14.0 exist on the cu126, cu130 and cu132 indexes (Linux x86_64/aarch64, Windows x64) and on
#    rocm7.2 / rocm7.14 (Linux x86_64). cu128 stops at 2.11.0, cu129 at 2.13.0.
#  * Driver floors: NVIDIA CUDA Toolkit release notes, Table 3 (minor-version compatibility): CUDA 13.x runs on
#    driver >= 580, CUDA 12.x on >= 525 (Linux 525.60.13 / Windows 528.33, the numbers uv's --torch-backend uses too).
#    CUDA 13.2's own driver branch is R595, so 580-594 gets cu130 and 595+ gets cu132.
#  * GPU generations (pytorch/pytorch RELEASE.md, releases 2.12-2.14): cu126 has compute capability 5.0-9.0
#    (Maxwell..Hopper); cu130/cu132 have 7.5-12.0 (Turing..Blackwell) -- CUDA 13 dropped Maxwell, Pascal and Volta.
#  * AMD: rocm7.2 rather than PyTorch's newer rocm7.14 (new wheel-based ROCm packaging with open regressions). The GPU
#    list is rocm7.2's, as in uv's crates/uv-torch/src/backend.rs.
#  * Intel Macs: the last x86_64 macOS torch is 2.2.2 and numba 0.67 has no Intel-Mac wheel. Apple Silicon: torch >= 2.12
#    needs macOS 14 (older macOS gets 2.11), numba/pyarrow need macOS 12. Windows on ARM: PyTorch has win_arm64 CPU
#    wheels but numba, llvmlite, pyarrow and pygame do not, so the x64 build is installed and Windows emulates it.
ROCM = "rocm7.2"
ROCM_GFX = {"gfx900", "gfx906", "gfx908", "gfx90a", "gfx942", "gfx950", "gfx1030", "gfx1100", "gfx1101", "gfx1102",
            "gfx1150", "gfx1151", "gfx1200", "gfx1201"}
# ponytail: rough disk needs in GB (torch wheels kept in uv's cache + the installed .venv + 1.3 GB data and cache), from
# the 2.14.0 wheel sizes: Windows cu130 2.0 GB, Linux cu130 0.55 GB + ~3 GB nvidia-* libraries, rocm7.2 6.2 GB, CPU 0.2 GB.
DISK_GB = {"cpu": 5, "mps": 5, "cuda": 12, "rocm": 25}

# Linux: started from a file manager without a terminal -> reopen in one so progress and questions are visible.
# (The same block is in install-flybrain-linux.sh.)
TERMINAL = '''\
if [ ! -t 0 ] && [ -z "${FLYBRAIN_TERM:-}" ] && [ "$(uname)" = Linux ] && [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
  export FLYBRAIN_TERM=1; me="$PWD/$(basename "$0")"
  for t in gnome-terminal kgx ptyxis konsole xfce4-terminal mate-terminal xterm; do
    command -v "$t" >/dev/null || continue
    case $t in
      gnome-terminal|kgx|ptyxis) exec "$t" -- bash "$me" "$@" ;;
      xfce4-terminal|mate-terminal) exec "$t" -x bash "$me" "$@" ;;
      *) exec "$t" -e bash "$me" "$@" ;;
    esac
  done
fi'''


def _sim(os_, os_ver, arch, cores, ram, disk, gpu=None, cpu=""):
    return dict(os=os_, os_ver=os_ver, arch=arch, bits=64, cpu=cpu, cores=cores, ram_gb=ram, disk_gb=disk, gpu=gpu)


SIMULATE = {  # hidden --simulate NAME: fake hardware, to show the plan another computer would get (implies --dry-run)
    "windows-nvidia": _sim("Windows", "11", "x86_64", 16, 32, 400,
                           dict(vendor="nvidia", name="NVIDIA GeForce RTX 4070", vram_gb=12, driver="581.57", cc=8.9)),
    "windows-pascal-6gb": _sim("Windows", "10", "x86_64", 8, 5.9, 120,
                               dict(vendor="nvidia", name="NVIDIA GeForce GTX 1060 6GB", vram_gb=6, driver="581.57", cc=6.1)),
    "windows-arm": _sim("Windows", "11", "arm64", 12, 16, 200, cpu="Snapdragon X Elite"),
    "linux-nvidia": _sim("Linux", "Ubuntu 24.04.3 LTS", "x86_64", 12, 32, 300,
                         dict(vendor="nvidia", name="NVIDIA GeForce RTX 3090", vram_gb=24, driver="570.172.08", cc=8.6)),
    "linux-amd": _sim("Linux", "Ubuntu 24.04.3 LTS", "x86_64", 16, 64, 500,
                      dict(vendor="amd", name="AMD Radeon RX 7900 XTX", gfx="gfx1100")),
    "linux-cpu": _sim("Linux", "Fedora Linux 42", "x86_64", 8, 16, 100),
    "intel-mac": _sim("Darwin", "13.6.9", "x86_64", 8, 16, 200, cpu="Intel Core i7-8850H"),
}


class Fail(Exception):
    """A problem to show in plain words, without a traceback."""


_log = None
YES = False


def say(msg: str = "") -> None:
    print(msg, flush=True)
    if _log:
        _log.write(msg + "\n"); _log.flush()


def ask(question: str, default: bool) -> bool:
    if YES:
        say(f"{question} yes (--yes)"); return True
    try:
        ans = input(f"{question} [{'Y/n' if default else 'y/N'}] ").strip().lower()
    except EOFError:
        ans = ""
    if _log:
        _log.write(f"{question} -> {ans or 'default'}\n")
    return ans.startswith("y") if ans else default


def sh(*cmd) -> str:
    """stdout of a command, '' when it is missing or fails (hardware detection must never crash the installer)."""
    try:
        return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, errors="replace", timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def run(cmd: list, live: bool = False, env: dict | None = None, why: str = "") -> None:
    """Run from the repo root. live=True leaves the terminal to the command (uv's progress bars) and, if it fails, runs
    it once more with the output captured into the log (a retry for flaky networks, and a record for troubleshooting)."""
    cmd = [str(c) for c in cmd]
    say("  $ " + shlex.join(cmd))
    if live:
        if subprocess.call(cmd, cwd=ROOT, env=env) == 0:
            return
        say("  That did not work; trying once more and recording the output in install/install.log ...")
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace")
    for line in p.stdout:
        print(line, end="", flush=True); _log.write(line)
    if p.wait():
        raise Fail(why or f"This step failed: {shlex.join(cmd)}")


def ver(s: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", s or "")[:3])


def _num(s: str) -> float:
    m = re.search(r"\d+(\.\d+)?", s)
    return float(m.group()) if m else 0.0


# ---------------------------------------------------------------------------------------------------- detection
def ram_gb() -> float | None:
    try:
        if os.name == "nt":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
                           [(n, ctypes.c_ulonglong) for n in ("total", "avail", "tpf", "apf", "tv", "av", "aev")]
            m = MEMORYSTATUSEX(dwLength=ctypes.sizeof(MEMORYSTATUSEX))
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.total / 2**30
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except Exception:
        return None


def nvidia() -> dict | None:
    exe = shutil.which("nvidia-smi") or next((p for p in (r"C:\Windows\System32\nvidia-smi.exe",
                                                          r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe")
                                              if os.path.exists(p)), None)
    if not exe:
        return None
    for fields in ("name,memory.total,driver_version,compute_cap", "name,memory.total,driver_version"):  # compute_cap: driver >= 510
        rows = [[x.strip() for x in r.split(",")] for r in sh(exe, f"--query-gpu={fields}", "--format=csv,noheader").splitlines()]
        rows = [r for r in rows if len(r) == fields.count(",") + 1]
        if rows:
            break
    else:
        return None
    r = max(rows, key=lambda r: _num(r[1]))                 # several cards: the one with the most memory
    return dict(vendor="nvidia", name=r[0], vram_gb=_num(r[1]) / 1024, driver=r[2],
                cc=(_num(r[3]) or None) if len(r) > 3 else None)


def amd_linux() -> dict | None:
    out = sh("rocminfo") or sh("/opt/rocm/bin/rocminfo")
    m = re.search(r"Name:\s+(gfx[0-9a-f]+)\s.*?Marketing Name:\s+([^\n]+)", out, re.S)
    if m:
        return dict(vendor="amd", gfx=m[1], name=m[2].strip())
    # No ROCm tools (PyTorch's ROCm wheels bring their own): trust lspci, but only for discrete cards -- the Radeon
    # graphics built into Ryzen laptops is not supported by ROCm.
    for line in sh("lspci").splitlines():
        if re.search(r"VGA|3D|Display", line) and re.search(r"AMD|ATI", line) and \
                re.search(r"Navi|Radeon (RX|Pro|VII)|Instinct|Vega 20|Arcturus|Aldebaran", line):
            return dict(vendor="amd", gfx=None, name=line.split(": ", 1)[-1].strip())
    return None


def detect() -> dict:
    osn, m = platform.system(), platform.machine().lower()
    arch = {"amd64": "x86_64", "x64": "x86_64", "aarch64": "arm64"}.get(m, m)
    if osn == "Windows":      # an emulated x64 Python on ARM still says AMD64; the environment tells the truth
        pa = (os.environ.get("PROCESSOR_ARCHITEW6432") or os.environ.get("PROCESSOR_ARCHITECTURE", "")).upper()
        if pa == "ARM64" or "ARM" in os.environ.get("PROCESSOR_IDENTIFIER", "").upper():
            arch = "arm64"
        elif pa == "X86":
            arch = "x86"
    hw = dict(os=osn, os_ver=platform.release(), arch=arch, cpu="", cores=os.cpu_count() or 1, ram_gb=ram_gb(),
              disk_gb=shutil.disk_usage(ROOT).free / 2**30, gpu=None,
              bits=32 if arch in ("x86", "i386", "i486", "i586", "i686", "armv6l", "armv7l") else 64)
    if osn == "Darwin":
        hw["os_ver"] = platform.mac_ver()[0]
        hw["cpu"] = sh("sysctl", "-n", "machdep.cpu.brand_string").strip()
        if sh("sysctl", "-n", "hw.optional.arm64").strip() == "1":      # Apple Silicon, even under Rosetta
            hw["arch"], hw["gpu"] = "arm64", dict(vendor="apple", name=f"{hw['cpu']} GPU")
    elif osn == "Windows":
        hw["gpu"] = nvidia()          # AMD/Intel graphics on Windows: PyTorch has no official build -> CPU
    elif osn == "Linux":
        try:
            hw["os_ver"] = platform.freedesktop_os_release().get("PRETTY_NAME", hw["os_ver"])
        except OSError:
            pass
        hw["gpu"] = nvidia() or amd_linux()
    return hw


# ---------------------------------------------------------------------------------------------------- the plan
def pick_cuda(driver: str, cc: float | None, osn: str) -> tuple[str | None, str]:
    """(PyTorch CUDA index tag, or None for "use the CPU build"; a note for the user). Thresholds: see the header."""
    d, floor = ver(driver), ((528, 33) if osn == "Windows" else (525, 60, 13))
    update = "update the NVIDIA driver (nvidia.com/drivers, or your Linux distribution's driver tool) and run the installer again"
    if cc and cc < 5.0:
        return None, "This NVIDIA card is too old for current PyTorch (Kepler or older), so FlyBrain uses the processor."
    if d < floor:
        return None, (f"NVIDIA driver {driver} is too old for current PyTorch (needs {'.'.join(map(str, floor))} or newer), "
                      f"so FlyBrain would use the processor. To use the graphics card, {update}.")
    if cc and cc < 7.5:
        return "cu126", ""     # Maxwell / Pascal / Volta: only the CUDA 12.6 build still has them
    if d >= (595,):
        return "cu132", ""
    if d >= (580,):
        return "cu130", ""
    if cc and cc >= 10:        # Blackwell (RTX 50xx) is not in cu126; cu128 has it but stops at torch 2.11
        return "cu128", f"Current PyTorch needs NVIDIA driver 580+ for this card, so the older PyTorch 2.11 is installed. For the newest, {update}."
    return "cu126", ""


def plan_for(hw: dict, force_cpu: bool) -> dict:
    """What to install: kind (cuda/rocm/mps/cpu), torch index (None = PyPI), problems (-> "might not run") and notes."""
    osn, g = hw["os"], hw["gpu"] or {}
    p = dict(kind="cpu", tag="", index=None, python="3.12", problems=[], notes=[])
    bad, note = p["problems"].append, p["notes"].append
    if hw["bits"] != 64:
        bad("This is a 32-bit system. PyTorch only exists for 64-bit systems.")
    if osn == "Darwin":
        mac = ver(hw["os_ver"])
        if hw["arch"] != "arm64":
            bad("This is an Intel Mac. PyTorch stopped making Intel-Mac versions after 2.2 (2024), and FlyBrain's numba "
                "library has none either, so the installation will most likely fail.")
        elif mac < (12,):
            bad(f"macOS {hw['os_ver']} is too old: FlyBrain's libraries need macOS 12 or newer.")
        else:
            if mac < (14,):
                note("macOS older than 14 gets an older PyTorch (2.11). Updating macOS is recommended, not required.")
            if force_cpu:
                note("--cpu: FlyBrain will be set to use the processor instead of the Apple GPU.")
            else:
                p["kind"] = "mps"                     # the standard PyPI wheel has Metal support
    elif osn in ("Windows", "Linux"):
        p.update(tag="cpu", index=PT + "cpu")         # explicit: PyPI's Linux torch is a 2.5 GB CUDA build
        if osn == "Windows" and hw["arch"] == "arm64":
            p["python"] = "cpython-3.12-windows-x86_64-none"
            bad("Windows on ARM: FlyBrain's libraries (numba, pyarrow, pygame) have no ARM versions for Windows, so the "
                "regular x64 version is installed and Windows runs it by emulation. Untested, and slow.")
        elif force_cpu:
            note("--cpu: installing the processor-only (CPU) version of PyTorch.")
        elif g.get("vendor") == "nvidia":
            tag, msg = pick_cuda(g["driver"], g.get("cc"), osn)
            if msg:
                note(msg)
            if tag:
                p.update(kind="cuda", tag=tag, index=PT + tag)
        elif g.get("vendor") == "amd":
            if g.get("gfx") and g["gfx"] not in ROCM_GFX:
                note(f"PyTorch's AMD (ROCm) version does not support this graphics chip ({g['gfx']}), so FlyBrain uses the processor.")
            else:
                p.update(kind="rocm", tag=ROCM, index=PT + ROCM)
                if not g.get("gfx"):
                    note("Could not confirm the exact AMD card (ROCm tools not installed). If PyTorch cannot use it, "
                         "FlyBrain falls back to the processor.")
    else:
        bad(f"{osn} is not supported (Windows, macOS and Linux are).")
    if hw["ram_gb"] is not None and hw["ram_gb"] < 7.5:      # "8 GB" machines report ~7.8
        bad(f"Only {hw['ram_gb']:.0f} GB of memory (RAM). FlyBrain needs at least 8 GB: building the brain takes several GB.")
    need = max(8, DISK_GB[p["kind"]])
    if hw["disk_gb"] is not None and hw["disk_gb"] < need:
        bad(f"Only {hw['disk_gb']:.0f} GB of free disk space; this installation needs about {need} GB.")
    return p


def verdict(hw: dict, p: dict) -> tuple[bool, str]:
    """(ask before installing?, the verdict line)."""
    if p["problems"]:
        return True, "MIGHT NOT RUN on this computer."
    if p["kind"] != "cpu":
        return False, f"GREAT - FlyBrain will run on your graphics card ({hw['gpu']['name']})."
    # ponytail: one measurement (0.3x real time on a 10-core Apple M5) scaled by core count, other CPUs taken as half as
    # fast per counted core (x86 counts hyper-threads). Swap for a 5-second benchmark if people find it far off.
    x = min(0.5, 0.3 * hw["cores"] / 10 * (1 if hw["os"] == "Darwin" and hw["arch"] == "arm64" else 0.5))
    return True, (f"WILL RUN SLOWLY - no usable graphics card, so FlyBrain runs on the {hw['cores']}-core processor at "
                  f"roughly {x:.2f}x real time (1 second of fly life takes about {1 / x:.0f} seconds).")


def kind_name(p: dict) -> str:
    return {"cuda": f"NVIDIA GPU build ({p['tag']})", "rocm": f"AMD GPU build ({p['tag']})",
            "mps": "Apple GPU (Metal) build", "cpu": "processor-only (CPU) build"}[p["kind"]]


def launcher_name(osn: str) -> str:
    return {"Windows": "Start FlyBrain.bat", "Darwin": "Start FlyBrain.command"}.get(osn, "start-flybrain.sh")


def report(hw: dict, p: dict, data_dir: Path) -> None:
    g, gb = hw["gpu"], (lambda v: "unknown" if v is None else f"{v:.0f} GB")
    if not g:
        gtxt = "no NVIDIA or AMD graphics card found" if hw["os"] != "Darwin" else "none usable (Intel Mac)"
    elif g["vendor"] == "nvidia":
        gtxt = f"{g['name']} ({g['vram_gb']:.0f} GB, driver {g['driver']}" + (f", compute capability {g['cc']}" if g["cc"] else "") + ")"
    elif g["vendor"] == "amd":
        gtxt = g["name"] + (f" ({g['gfx']})" if g["gfx"] else "")
    else:
        gtxt = f"{g['name']} (Metal)"
    say("\nYour computer")
    say(f"  System      {({'Darwin': 'macOS'}).get(hw['os'], hw['os'])} {hw['os_ver']} ({hw['arch']}, {hw['bits']}-bit)")
    say(f"  Processor   {hw['cpu'] + ', ' if hw['cpu'] else ''}{hw['cores']} cores")
    say(f"  Memory      {gb(hw['ram_gb'])}")
    say(f"  Free disk   {gb(hw['disk_gb'])}")
    say(f"  Graphics    {gtxt}")
    torch = "uv pip install --python .venv torch" + (f" --index-url {p['index']}" if p["index"] else "   (standard PyPI wheel)")
    say("\nPlan")
    for i, s in enumerate([
            f"Python 3.12 environment in .venv (uv venv --python {p['python']}; an existing working one is kept)",
            f"PyTorch, {kind_name(p)}:\n       {torch}",
            "FlyBrain and its libraries: uv pip install --python .venv -e .",
            f"Brain data, 3 files (~1.1 GB) -> {data_dir}\n       (files already there are checked and kept; downloads resume)",
            "Build the brain cache in cache/ (~15 s, needs several GB of memory; kept if already built)",
            f"Write the launcher \"{launcher_name(hw['os'])}\"" + ("" if hw["os"] == "Darwin" else " and offer a Desktop shortcut")], 1):
        say(f"  {i}. {s}")


# ---------------------------------------------------------------------------------------------------- install steps
def get_data(data_dir: Path) -> None:
    spec = importlib.util.spec_from_file_location("fetch_data", ROOT / "scripts" / "fetch_data.py")
    fd = importlib.util.module_from_spec(spec); spec.loader.exec_module(fd)      # reuse its manifest, hashing, download
    files = [f for f in json.loads(Path(fd.MANIFEST).read_text(encoding="utf-8"))["malecns"]["files"] if f["path"] in DATA_FILES]
    if len(files) != len(DATA_FILES):
        raise Fail("flybrain/data/manifest.json does not list the data files this installer expects.")
    data_dir.mkdir(parents=True, exist_ok=True)
    if data_dir == ROOT / "data" and not (data_dir / ".gitignore").exists():
        (data_dir / ".gitignore").write_text("# downloaded by install/install.py, not part of the repository\n*\n")
    for f in files:
        say(f"  {f['path']} ({f['size_mb']:,.0f} MB)")
        for attempt in range(3):
            try:
                st = fd.fetch(f["url"], str(data_dir / f["path"]), f.get("sha256"))
            except Exception as e:                  # fetch() keeps the .part file; the next attempt resumes it
                st = f"download interrupted ({e})"
            say("    " + {"present": "already there, checked", "fetched": "downloaded and checked"}.get(st, st))
            if st in ("present", "fetched"):
                break
            time.sleep(5)
        else:
            raise Fail(f"Could not download {f['path']}. Check the internet connection (or proxy) and run the installer "
                       "again - it continues where it stopped.")


def write_launcher(osn: str, data_dir: Path, force_cpu: bool) -> Path:
    rel = os.path.relpath(data_dir, ROOT) if data_dir.is_relative_to(ROOT) else None
    if osn == "Windows":
        data = "%~dp0" + rel if rel else str(data_dir).replace("%", "%%")
        lines = ["@echo off", "rem Starts FlyBrain. Written by install\\install.py - run the installer again to update it.",
                 "title FlyBrain", 'pushd "%~dp0"', f'set "FLYBRAIN_DATA={data}"'] + \
                (['set "FLYBRAIN_DEVICE=cpu"'] if force_cpu else []) + \
                [f"echo Starting FlyBrain. Your browser will open {URL} in a moment.",
                 "echo Keep this window open while you use FlyBrain. Close it to stop FlyBrain.",
                 '".venv\\Scripts\\python.exe" scripts\\serve.py --open %*',
                 "if errorlevel 1 pause"]
        if not data.isascii():
            lines.insert(1, "chcp 65001 >nul")
        path = ROOT / launcher_name(osn)
        path.write_bytes(("\r\n".join(lines) + "\r\n").encode("utf-8"))     # cmd.exe wants CRLF
        return path
    data = '"$PWD"/' + shlex.quote(rel) if rel else shlex.quote(str(data_dir))
    lines = ["#!/bin/bash", "# Starts FlyBrain. Written by install/install.py - run the installer again to update it.",
             'cd "$(dirname "$0")" || exit 1'] + ([TERMINAL] if osn == "Linux" else []) + \
            [f"export FLYBRAIN_DATA={data}"] + (["export FLYBRAIN_DEVICE=cpu"] if force_cpu else []) + \
            [f'echo "Starting FlyBrain. Your browser will open {URL} in a moment."',
             'echo "Keep this window open while you use FlyBrain. Close it (or press Ctrl+C) to stop FlyBrain."',
             './.venv/bin/python scripts/serve.py --open "$@"; rc=$?',
             'if [ $rc -ne 0 ] && [ $rc -ne 130 ]; then echo; echo "FlyBrain stopped with an error (see above)."; '
             '[ -t 0 ] && read -r -p "Press Enter to close..." _; fi']
    path = ROOT / launcher_name(osn)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def desktop_shortcut(osn: str, launcher: Path) -> list[Path]:
    if osn == "Windows":
        q = lambda s: "'" + str(s).replace("'", "''") + "'"
        ps = (f"$l = Join-Path ([Environment]::GetFolderPath('Desktop')) 'FlyBrain.lnk'; "
              f"$s = (New-Object -ComObject WScript.Shell).CreateShortcut($l); $s.TargetPath = {q(launcher)}; "
              f"$s.WorkingDirectory = {q(ROOT)}; $s.Save(); $l")
        out = sh("powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps).strip()
        return [Path(out)] if out else []
    exe = '"' + re.sub(r'([\\"`$])', r"\\\1", str(launcher)).replace("%", "%%") + '"'     # desktop-entry Exec quoting
    entry = ("[Desktop Entry]\nType=Application\nName=FlyBrain\nComment=Whole fruit-fly brain simulation\n"
             f"Exec=bash {exe}\nPath={ROOT}\nTerminal=true\nIcon=applications-science\nCategories=Science;Education;\n")
    apps = Path.home() / ".local" / "share" / "applications"
    apps.mkdir(parents=True, exist_ok=True)
    desk = Path(sh("xdg-user-dir", "DESKTOP").strip() or Path.home() / "Desktop")
    made = []
    for d in [apps] + ([desk] if desk.is_dir() and desk != Path.home() else []):
        f = d / "flybrain.desktop"
        f.write_text(entry, encoding="utf-8"); f.chmod(0o755)
        sh("gio", "set", f, "metadata::trusted", "true")         # GNOME: launch without a "trust this?" prompt
        made.append(f)
    return made


def install(hw: dict, p: dict, data_dir: Path, force_cpu: bool) -> None:
    uv = os.environ.get("UV") or shutil.which("uv")               # `uv run` sets UV to its own path
    if not uv:
        raise Fail("uv was not found. Start the installer with the double-click file for your system.")
    vpy = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    env = dict(os.environ, FLYBRAIN_DATA=str(data_dir), PYTHONUNBUFFERED="1")
    env.pop("FLYBRAIN_DEVICE", None)
    t_all = t = time.time()

    def step(n: int, title: str) -> None:
        nonlocal t
        if n > 1:
            say(f"  (took {time.time() - t:.0f} s)")
        t = time.time()
        say(f"\n[{n}/6] {title}")

    step(1, "Python environment (.venv)")
    if vpy.exists() and subprocess.run([vpy, "-c", "import sys; sys.exit(sys.version_info < (3, 12))"],
                                       capture_output=True).returncode == 0:
        say("  the existing .venv works - keeping it")
    else:
        run([uv, "venv", "--clear", "--python", p["python"], ROOT / ".venv"], live=True)

    step(2, f"PyTorch, {kind_name(p)}")
    cur = sh(vpy, "-c", "import torch; print(torch.__version__)").strip()      # '' when missing or broken
    cmd = [uv, "pip", "install", "--python", vpy, "torch"] + (["--index-url", p["index"]] if p["index"] else [])
    if not cur or cur.partition("+")[2] != p["tag"]:
        if cur:
            say(f"  replacing PyTorch {cur} with the {p['tag'] or 'standard'} build")
        cmd += ["--reinstall-package", "torch"]
    if p["kind"] in ("cuda", "rocm"):
        say("  (a large download, 2-6 GB: the window may look idle for a while)")
    run(cmd, live=True)

    step(3, "FlyBrain and its libraries")
    run([uv, "pip", "install", "--python", vpy, "-e", ROOT], live=True)    # torch is already satisfied and kept

    step(4, "Checking PyTorch")
    r = subprocess.run([vpy, "-c", "import torch, flybrain.device as d; print(torch.__version__, d.default_device().type)"],
                       cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    _log.write(r.stdout + r.stderr)
    if r.returncode:
        raise Fail("FlyBrain could not load PyTorch:\n" + "\n".join((r.stderr or r.stdout).strip().splitlines()[-8:]))
    tv, dev = r.stdout.split()[-2:]
    say(f"  PyTorch {tv} works; FlyBrain will run on: "
        + {"cuda": "the graphics card", "mps": "the Apple GPU (Metal)", "cpu": "the processor (CPU)"}.get(dev, dev))
    want = {"cuda": "cuda", "rocm": "cuda", "mps": "mps"}.get(p["kind"], "cpu")    # ROCm torch calls AMD GPUs "cuda"
    if want != "cpu" and dev != want:
        say("  ! The graphics card was expected, but PyTorch cannot use it, so FlyBrain will run on the processor (slowly)."
            "\n    Usual cause: an outdated graphics driver. Update it, restart, and run the installer again.")

    step(5, f"Brain data -> {data_dir}")
    get_data(data_dir)

    step(6, "Brain cache (built once)")
    if all((ROOT / "cache" / n).exists() for n in ("W_post_pre.npz", "neurons.parquet")):
        say("  cache/ is already built - keeping it (delete the cache folder to rebuild it)")
    else:
        run([vpy, "-m", "flybrain.connectome"], env=env,
            why="Building the brain cache failed - usually not enough free memory. Close other programs and run the installer again.")
    say(f"  (took {time.time() - t:.0f} s)")

    launcher = write_launcher(hw["os"], data_dir, force_cpu)
    rel = os.path.relpath(data_dir, ROOT) if data_dir.is_relative_to(ROOT) else str(data_dir)
    CONF.write_text(f"# written by install/install.py (read again when it re-runs); relative paths are from the FlyBrain folder\n"
                    f"FLYBRAIN_DATA={rel}\n", encoding="utf-8")
    made = []
    if hw["os"] != "Darwin" and ask("\nPut a FlyBrain shortcut on your Desktop?", True):
        made = desktop_shortcut(hw["os"], launcher)
        say("  " + (", ".join(map(str, made)) if made else "could not create it - use the launcher in the FlyBrain folder"))
    say(f"\nFlyBrain is installed (took {(time.time() - t_all) / 60:.1f} minutes).")
    say(f'To start it, double-click "{launcher.name}" in the FlyBrain folder' + (" or the FlyBrain Desktop icon" if made else "") + ".")
    say(f"It opens {URL} in your browser. The first start takes a minute or two.")


def selftest() -> None:
    L, W = "Linux", "Windows"
    assert pick_cuda("595.10", 8.9, L)[0] == "cu132" and pick_cuda("581.57", 8.6, W)[0] == "cu130"
    assert pick_cuda("570.172.08", 8.6, L)[0] == "cu126" and pick_cuda("581.57", 6.1, W)[0] == "cu126"   # Pascal
    assert pick_cuda("572.16", 12.0, W)[0] == "cu128"                                                  # Blackwell, old driver
    assert pick_cuda("525.60.13", None, L)[0] == "cu126" and pick_cuda("525.60.13", None, W)[0] is None
    assert pick_cuda("470.256", 7.5, L)[0] is None and pick_cuda("600.1", 3.7, L)[0] is None           # old driver / Kepler
    kinds = {k: plan_for(hw, False)["kind"] for k, hw in SIMULATE.items()}
    assert kinds == {"windows-nvidia": "cuda", "windows-pascal-6gb": "cuda", "windows-arm": "cpu", "linux-nvidia": "cuda",
                     "linux-amd": "rocm", "linux-cpu": "cpu", "intel-mac": "cpu"}, kinds
    assert [verdict(SIMULATE[k], plan_for(SIMULATE[k], False))[0] for k in ("windows-nvidia", "linux-cpu", "intel-mac")] == [False, True, True]
    print("selftest ok")


def main(argv: list[str] | None = None) -> int:
    global _log, YES
    ap = argparse.ArgumentParser(description="Install FlyBrain (see install/README-install.md).")
    ap.add_argument("--yes", "-y", action="store_true", help="answer yes to every question")
    ap.add_argument("--cpu", action="store_true", help="use the processor even if there is a usable graphics card")
    ap.add_argument("--dry-run", action="store_true", help="show the hardware report and the plan; change nothing")
    ap.add_argument("--data-dir", help="folder with (or for) the MaleCNS data files, instead of data/ in this folder")
    ap.add_argument("--simulate", choices=sorted(SIMULATE), help=argparse.SUPPRESS)
    ap.add_argument("--selftest", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.selftest:
        selftest(); return 0
    YES, a.dry_run = a.yes, a.dry_run or bool(a.simulate)
    if not a.dry_run:
        _log = open(LOG, "a", encoding="utf-8")
        _log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  install.py {shlex.join(sys.argv[1:])}  (Python {platform.python_version()})\n")
    hw = SIMULATE[a.simulate] if a.simulate else detect()
    conf = {}
    if CONF.exists():
        conf = dict(l.split("=", 1) for l in CONF.read_text(encoding="utf-8").splitlines() if "=" in l and not l.startswith("#"))
    data_dir = (ROOT / Path(a.data_dir or conf.get("FLYBRAIN_DATA") or "data").expanduser()).resolve()
    say("FlyBrain installer" + (f"   [simulated computer: {a.simulate}]" if a.simulate else ""))
    p = plan_for(hw, a.cpu)
    report(hw, p, data_dir)
    ask_first, v = verdict(hw, p)
    say(f"\nVerdict: {v}")
    for m in p["problems"]:
        say(f"  ! {m}")
    for m in p["notes"]:
        say(f"  - {m}")
    if a.dry_run:
        say(("\nA real run would now ask: Install anyway? [y/N]" if ask_first else "") + "\nDry run: nothing was changed.")
        return 0
    if ask_first and not ask("\nInstall anyway?", False):
        say("OK - nothing was installed.")
        return 1
    install(hw, p, data_dir, a.cpu)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        say("\nStopped. Run the installer again to continue where it left off."); sys.exit(130)
    except Fail as e:
        say(f"\nPROBLEM: {e}"); sys.exit(1)
    except Exception:
        if _log:
            _log.write(traceback.format_exc())
        traceback.print_exc()
        say("\nPROBLEM: unexpected error (above). Details are in install/install.log."); sys.exit(1)
