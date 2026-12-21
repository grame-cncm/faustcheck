"""The AOT build of a test with the project's architecture, and the reading of its renders.

A build is `faust -single|-double -a ARCH` then the C++ compiler, ARCH the
architecture of the project (faustcheck.project: faustlibraries'
arch/precision_arch.cpp, which writes the outputs in a binary file and takes
a control setting). It is stored with its commands and the versions of both compilers
(`NAME.PRECISION.cmd`), and redone when a library, the test file or the
architecture is newer, or when a command or a compiler changed: a build made
with other options, or by another faust or C++ compiler, is never silently
reused. In faustlibraries, check_precision.py, check_jumps.py, check_long.py,
check_sr.py, check_backends.py --compare, check_identical.py --outputs, and
check_extremes.py and check_reinit.py with --aot share these builds.
"""

import functools
import glob
import json
import os
import re
import shlex
import subprocess

import numpy as np

from . import project

DEFAULT_CXX_OPTIONS = "-O2"
# Named compilations for check_precision.py --matrix: (Faust options, C++ options).
CONFIGS = {
    "default": ("", DEFAULT_CXX_OPTIONS),
    "fast-math": ("", "-O3 -ffast-math"),
    "vec": ("-vec", DEFAULT_CXX_OPTIONS),
    "ocpp": ("-lang ocpp", DEFAULT_CXX_OPTIONS),
}


def __getattr__(name):
    """build.ARCH: the architecture of the configured project."""
    if name == "ARCH":
        return project.get().arch
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_PROJECT_ARCH = object()


def newest_source(dsp, arch=_PROJECT_ARCH):
    """The time of the newest of the project's sources, the test file and ARCH (default:
    the project's; None: no architecture, for a script that only runs faust)."""
    proj = project.get()
    if arch is _PROJECT_ARCH:
        arch = proj.arch
    libs = [p for pattern in proj.sources for p in glob.glob(os.path.join(proj.root, pattern))]
    return max(os.path.getmtime(p) for p in libs + [dsp] + ([arch] if arch else []))


class Config:
    """One way of compiling the tests: its Faust and C++ options, its build dir, the
    architecture file (default: the project's; faustlibraries' check_long.py gives its
    long_arch.cpp) and the directory of the libraries (default: the project's root, which
    it replaces among the -I directories; check_sr.py gives its copy with other noises)."""

    def __init__(self, name, faust_options, cxx_options, build_dir, arch=None, lib_dir=None):
        proj = project.get()
        self.name = name
        self.faust_options = shlex.split(faust_options)
        self.cxx_options = shlex.split(cxx_options)
        self.build_dir = build_dir
        self.arch = arch or proj.arch
        self.lib_dir = lib_dir or proj.root
        if not self.arch:
            raise RuntimeError("no architecture for the AOT builds: faustcheck.configure(arch=...)")

    def describe(self):
        return (f"faust {' '.join(self.faust_options) or '(no option)'}, "
                f"c++ {' '.join(self.cxx_options)}")


def default_config(build_dir):
    """The default compilation (faust without option, c++ -O2), built in BUILD_DIR."""
    return Config("default", *CONFIGS["default"], build_dir)


@functools.lru_cache(maxsize=None)
def compiler_version(compiler):
    """The first line of `compiler --version`, part of a build's stamp."""
    try:
        r = subprocess.run([compiler, "--version"], capture_output=True, text=True)
        return (r.stdout.strip().splitlines() or [""])[0]
    except OSError:
        return ""


def build(dsp, name, precision, cfg, args, newest=None):
    """Build test NAME of DSP in PRECISION (`single`, `double`) with CFG; ARGS gives
    `faust` and `cxx`. A build older than NEWEST (default: newest_source) is redone.
    Returns (executable, None), or (None, the error)."""
    exe = os.path.join(cfg.build_dir, f"{name}.{precision}")
    cpp = exe + ".cpp"
    proj = project.get()
    includes = []
    for d in proj.includes:
        includes += ["-I", cfg.lib_dir if d == proj.root else d]
    faust_cmd = [args.faust, *cfg.faust_options, f"-{precision}", "-t", "0", *includes,
                 "-a", cfg.arch, "-pn", name, dsp, "-o", cpp]
    cxx_cmd = [args.cxx, *cfg.cxx_options, "-std=c++17", cpp, "-o", exe]
    # The commands and the compiler versions are stored next to the build: a
    # build made with other options, or by another faust or C++ compiler, is
    # redone, not silently reused.
    stamp = exe + ".cmd"
    stamp_text = json.dumps([faust_cmd, cxx_cmd,
                             compiler_version(args.faust), compiler_version(args.cxx)])
    if newest is None:
        newest = newest_source(dsp, cfg.arch)
    if (os.path.exists(exe) and os.path.getmtime(exe) >= newest
            and os.path.exists(stamp) and open(stamp).read() == stamp_text):
        return exe, None
    # faust looks for libraries in the current directory before the -I ones:
    # compile from the library directory so that the libraries under test are the ones used.
    r = subprocess.run(faust_cmd, capture_output=True, text=True, cwd=cfg.lib_dir)
    if r.returncode != 0:
        return None, "faust: " + (r.stderr.strip().splitlines() or ["?"])[-1]
    r = subprocess.run(cxx_cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return None, "c++: " + (r.stderr.strip().splitlines() or ["?"])[0]
    with open(stamp, "w") as f:
        f.write(stamp_text)
    return exe, None


def config_dir(faust_options, cxx_options):
    """Build subdirectory of a non-default compilation, named after its options."""
    slug = re.sub(r"[^A-Za-z0-9.+-]+", "_", f"{faust_options} {cxx_options}".strip())
    return "cfg_" + slug.strip("_")


def render(exe, sr, frames, path, controls=None):
    """Render FRAMES at SR into PATH and read it back; CONTROLS is the
    harness's optional slider setting (min, max, min:I, max:I)."""
    r = subprocess.run([exe, str(frames), str(sr), path] + ([controls] if controls else []),
                       capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"{os.path.basename(exe)} exited with {r.returncode} at {sr} Hz")
    with open(path, "rb") as f:
        channels = int(np.frombuffer(f.read(4), dtype=np.int32)[0])
        data = np.frombuffer(f.read(), dtype=np.float64)
    os.remove(path)
    return data.reshape(-1, channels) if channels else np.zeros((frames, 0))


def controls(exe):
    """The sliders and number entries of a build: (index, min, max, init, label)."""
    r = subprocess.run([exe, "1", "48000", os.devnull, "list"], capture_output=True, text=True,
                       timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"{os.path.basename(exe)} list exited with {r.returncode}")
    out = []
    for line in r.stdout.splitlines():
        i, lo, hi, init, label = line.split("\t", 4)
        out.append((int(i), float(lo), float(hi), float(init), label))
    return out
