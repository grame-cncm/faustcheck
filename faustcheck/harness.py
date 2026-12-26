"""A test rendered by faustprobe with the schedule of faustlibraries' harnesses.

faustlibraries' AOT harnesses (`arch/precision_arch.cpp`, `arch/long_arch.cpp`)
render a test with the inputs at zero, every button and checkbox pressed until
FRAMES/2 and released there, the sliders at their default value or a bound.
The suites (faustcheck.suites) render it so with faustprobe, any of its three
implementations (faustcheck.project: `faustprobe=`), written in its options:

- `--in zero` (or what the option --input of a suite gives), `--block N` (512; 1024
  for a long render);
- `--set PATH=1 --at FRAMES/2 PATH=0` for every button and checkbox. faustprobe
  cuts the block at FRAMES/2 but keeps its grid of N frames, where
  precision_arch.cpp starts a new grid there: the same samples but for a program
  whose output moves with the block size and that has a button, which no test
  of faustlibraries was in December 2026 (`--check block=37,500`, 190 tests);
- a setting of the sliders (extremes): `--points` with one row per setting, its
  columns the paths in the order of the user interface, the order of the
  harness's controls.

The controls are read from `faust -json`, in that order (faustprobe lists them
sorted by path, with the same paths): it costs no JIT compilation. Their values
are not: `faust -json` writes them with 6 significant digits (-100000.5 becomes
-100000, 1.1920929e-07 falls below its own minimum); `values` reads them from
faustprobe.

The C++ port (`tools/faustprobe` in the Faust repository) is libfaust, the
compiler the libraries are released for; faustlibraries requires it. It must be
linked with a libfaust that contains commit 407e4d962 of the Faust repository
(isnan and isinf in -single, December 2026): with an older one, the JIT calls
ma.isnan and ma.isinf at address 0. `find` checks this, once per process. In
-single, the LLVM backend does not write the smoothers by their error as the C
and C++ generators do (Faust 727996a11, November 2026): a long render in
single precision drifts where the C++ build does not.

faustprobe imports from its current directory ahead of -I: it runs here from a
temporary directory, with the project's -I directories.
"""

import functools
import glob
import json
import os
import shutil
import subprocess
import tempfile

from . import project

SCHEMA_VERSION = 1
NAMES = {"c++": "the C++ port of faustprobe", "rust": "the faustprobe of faust-rs",
         "typescript": "the TypeScript port of faustprobe", "any": "faustprobe"}
HOW_TO_GET = {
    "c++": ("make -C tools/faustprobe in the Faust repository (libfaust with the LLVM backend, "
            "commit 407e4d962 or later), then --faustprobe PATH, $FAUSTPROBE_CPP, or "
            "`faustprobe-cpp` on the PATH"),
    "rust": ("cargo build --release -p cranelift-ffi --bin faustprobe in faust-rs, then "
             "--faustprobe PATH, $FAUSTPROBE, $FAUST_RS/target/release/faustprobe, or the PATH"),
    "typescript": "npm install -g @grame/faustprobe, then --faustprobe PATH, $FAUSTPROBE_TS, or the PATH",
    "any": "--faustprobe PATH, $FAUSTPROBE, or faustprobe on the PATH",
}

# isnan and isinf of the input in -single: a libfaust before 407e4d962 crashes on it
_SELF_TEST = 'import("stdfaust.lib");\nprocess = _ <: ma.isnan, ma.isinf :> _;\n'


def add_options(p, probe_default=True):
    """--faustprobe, and --aot (faustprobe by default) or --probe (the AOT build by
    default, PROBE_DEFAULT false); both set args.aot."""
    name = NAMES[project.get().faustprobe]
    if probe_default:
        p.add_argument("--aot", action="store_true",
                       help=f"build every test with faust and the C++ compiler instead of rendering it "
                            f"with {name}")
    else:
        p.add_argument("--probe", dest="aot", action="store_false", default=True,
                       help=f"render with {name} instead of building every test")
    p.add_argument("--faustprobe", help=f"{name} ({HOW_TO_GET[project.get().faustprobe]})")


# how reports name the renderer: faustlibraries' reports of December 2026 say
# "faustprobe C++ port (PATH)"
LABELS = {"c++": "faustprobe C++ port", "rust": "faustprobe of faust-rs",
          "typescript": "faustprobe TypeScript port"}


@functools.lru_cache(maxsize=None)
def _provenance(path):
    r = subprocess.run([path, "-v", "--format", "json"], capture_output=True, text=True, timeout=60)
    try:
        return json.loads(r.stdout).get("provenance", {})
    except json.JSONDecodeError:
        return {}


# What the suites ask of faustprobe, and how its --help shows it: the options of
# December 2026 (faust-rs b0081b7a, the C++ port e802366ea, the TypeScript port 33aebfe).
_NEEDED = ("--segment", "reinit=", "--non-finite", "--points", "--bargraphs")
# What one suite alone asks: a faustprobe without it still runs the others.
# clicks: faust-rs 3d7744ef, the C++ port 4f4069f26, the TypeScript port 7b9d799.
_NEEDED_BY = {"clicks": ("--describe-every", "click-at")}


def _missing(path, suite=None):
    """What faustprobe at PATH does not know of _NEEDED, and of what SUITE adds to it."""
    r = subprocess.run([path, "--help"], capture_output=True, text=True, timeout=60)
    text = r.stdout + r.stderr
    return [o for o in _NEEDED + _NEEDED_BY.get(suite, ()) if o not in text]


def _candidates(given, implementation):
    env = os.environ.get
    rs = os.path.join(env("FAUST_RS"), "target", "release", "faustprobe") if env("FAUST_RS") else None
    cpp = [env("FAUSTPROBE_CPP"), shutil.which("faustprobe-cpp")]
    plain = [env("FAUSTPROBE"), shutil.which("faustprobe")]
    order = {"c++": cpp + plain, "rust": [env("FAUSTPROBE"), rs, shutil.which("faustprobe")],
             "typescript": [env("FAUSTPROBE_TS")] + plain, "any": plain + cpp + [rs]}[implementation]
    return [given] + order


@functools.lru_cache(maxsize=None)
def find(given=None, implementation=None, suite=None):
    """(faustprobe, None), or (None, why none is usable): GIVEN, then the places of
    IMPLEMENTATION (default: the project's), the first whose provenance names that
    implementation (any, for `any`) and that knows what SUITE needs. The C++ port must also
    pass the isnan/isinf test of its libfaust (commit 407e4d962 of Faust)."""
    implementation = implementation or project.get().faustprobe
    name = NAMES[implementation]
    seen, skipped = [], []
    for cand in _candidates(given, implementation):
        if not cand:
            continue
        # absolute: the renders run from a temporary directory
        path = os.path.abspath(os.path.expanduser(cand))
        if not os.path.isfile(path) or path in seen:
            continue
        seen.append(path)
        prov = _provenance(path)
        found = prov.get("implementation")
        if implementation != "any" and found != implementation:
            if cand == given:
                return None, f"{path} is not {name} (implementation {found!r})"
            skipped.append(f"{path} is the {found} implementation")
            continue
        missing = _missing(path, suite)
        if missing:
            since = "23 December 2026" if suite in _NEEDED_BY else "December 2026"
            why = f"{path} ({found}) is older than {since}: it lacks {', '.join(missing)}"
            if cand == given or implementation != "any":
                return None, f"{why}; rebuild it ({HOW_TO_GET[found or 'any']})"
            skipped.append(why)
            continue
        if found == "c++":
            with tempfile.TemporaryDirectory() as tmp:
                dsp = os.path.join(tmp, "selftest.dsp")
                with open(dsp, "w") as f:
                    f.write(_SELF_TEST)
                r = subprocess.run([path, "--single", *project.get().include_options(), "-n", "1",
                                    "--quiet", dsp], capture_output=True, text=True, timeout=120, cwd=tmp)
            if r.returncode != 0:
                return None, (f"{path} (libfaust {prov.get('libfaust')}) fails on ma.isnan and ma.isinf "
                              f"in -single (exit {r.returncode}): link it with a libfaust that contains "
                              f"commit 407e4d962")
        return path, None
    found_none = f"{name} is not found: {HOW_TO_GET[implementation]}"
    return None, found_none + "".join(f"; {why}" for why in skipped)


def require(args, prog):
    """Set args.probe to faustprobe unless --aot; False after telling why on stderr."""
    args.probe = None
    if args.aot:
        return True
    args.probe, why = find(args.faustprobe)
    if why:
        print(f"{prog}: {why}; or --aot", flush=True)
        return False
    return True


def describe(args):
    """What renders, for the --json header and the summary line."""
    if args.aot:
        return "faust and the C++ compiler (--aot)"
    impl = _provenance(args.probe).get("implementation")
    return f"{LABELS.get(impl, 'faustprobe')} ({args.probe})"


def run(probe, spec, options, precision="single", timeout=3600):
    """Run the port on test SPEC (dsp, name) with OPTIONS, from a temporary directory.
    Returns the completed process."""
    dsp, name = spec
    with tempfile.TemporaryDirectory() as tmp:
        return subprocess.run([probe, f"--{precision}", *project.get().include_options(),
                               "-pn", name, *options, os.path.abspath(dsp)],
                              capture_output=True, text=True, timeout=timeout, cwd=tmp)


def run_json(probe, spec, options, precision="single", timeout=3600):
    """(the JSON document of a run, the completed process), or (None, the process) when
    it printed none (an error before rendering: its stderr says which)."""
    r = run(probe, spec, [*options, "--format", "json"], precision, timeout)
    try:
        doc = json.loads(r.stdout)
    except json.JSONDecodeError:
        return None, r
    if doc.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError(f"faustprobe JSON schema_version {doc.get('schema_version')}, "
                           f"faustcheck reads {SCHEMA_VERSION}")
    return doc, r


def error_of(r):
    """The error a failed run printed, on one line."""
    lines = (r.stderr.strip() or r.stdout.strip() or f"exit {r.returncode}").splitlines()
    return " / ".join(line.strip() for line in lines[:2])


def controls(spec, args):
    """The controls of test SPEC in the order of its user interface, the order of
    precision_arch.cpp (its `list`, the I of `min:I`): dicts with path, kind (button,
    checkbox, slider, nentry), init, min and max, read from `faust -json`, which
    costs no JIT compilation (faustprobe sorts them by path, with the same paths).
    Their init, min and max have 6 significant digits: `values` gives them exactly.
    Read once per file, compiler and process name (a program that faust-rs compiles
    in minutes is read once for the two renders of `long`); `--timeout 0`, which
    faust and faust-rs both take, lifts the compiler's 120 s limit, this call's
    own being 10 minutes."""
    return [dict(c) for c in _interface(spec, args)[1]]


def inputs(spec, args):
    """The number of inputs of test SPEC, read with its controls."""
    return _interface(spec, args)[0]


def _interface(spec, args):
    dsp, name = spec
    path = os.path.abspath(dsp)
    return _read_interface(path, os.path.getmtime(path), name, args.faust,
                           tuple(project.get().include_options()))


@functools.lru_cache(maxsize=None)
def _read_interface(path, mtime, name, faust, includes):
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run([faust, "--timeout", "0", "-json", "-pn", name, *includes,
                            "-O", tmp, "-o", "x.cpp", path],
                           capture_output=True, text=True, timeout=600, cwd=tmp)
        found = glob.glob(os.path.join(tmp, "*.json"))
        if r.returncode != 0 or not found:
            raise RuntimeError("faust -json: " + ((r.stderr.strip().splitlines() or ["?"])[-1]))
        with open(found[0]) as f:
            doc = json.load(f)

    kinds = {"button": "button", "checkbox": "checkbox", "hslider": "slider", "vslider": "slider",
             "nentry": "nentry"}

    def walk(items):
        for item in items:
            if "items" in item:
                yield from walk(item["items"])
            elif item.get("type") in kinds:
                kind = kinds[item["type"]]
                ranged = kind in ("slider", "nentry")
                yield {"path": item["address"], "kind": kind,
                       "init": float(item["init"]) if ranged else 0.0,
                       "min": float(item["min"]) if ranged else 0.0,
                       "max": float(item["max"]) if ranged else 1.0}
    return int(doc["inputs"]), tuple(walk(doc["ui"]))


def params(probe, spec, precision="single"):
    """What faustprobe lists of SPEC (--list-params), at the cost of one compilation: its
    controls and its bargraphs, dicts with path, kind, init, min and max."""
    doc, r = run_json(probe, spec, ["--list-params"], precision, timeout=600)
    if doc is None:
        raise RuntimeError(error_of(r))
    return doc["controls"]


def values(probe, spec, ctrls, precision="single"):
    """CTRLS with the init, min and max that faustprobe reads from the program (the
    values faust -json rounds to 6 digits), at the cost of one compilation."""
    exact = {c["path"]: c for c in params(probe, spec, precision)}
    return [{**c, **{k: float(exact[c["path"]][k]) for k in ("init", "min", "max")}} for c in ctrls]


def resolve(listed, fragment, kinds=None):
    """The one of LISTED (params) that FRAGMENT names, as faustprobe's --set reads it: a whole
    path or the end of one; of KINDS only, when given. Raises ValueError when none or several."""
    found = [c for c in listed if (kinds is None or c["kind"] in kinds)
             and (c["path"] == fragment or c["path"].endswith("/" + fragment.lstrip("/")))]
    exact = [c for c in found if c["path"] == fragment]
    if len(exact or found) != 1:
        what = "bargraph" if kinds == ("bargraph",) else "control"
        raise ValueError(f"no {what} {fragment}" if not found else
                         f"several {what}s {fragment}: {', '.join(c['path'] for c in found)}")
    return (exact or found)[0]


def switches(ctrls, frames):
    """The options that press every button and checkbox until FRAMES/2."""
    out = []
    for c in ctrls:
        if c["kind"] in ("button", "checkbox"):
            out += ["--set", f"{c['path']}=1", "--at", str(frames // 2), f"{c['path']}=0"]
    return out
