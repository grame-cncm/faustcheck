"""The project whose Faust code is checked: where it is, how it compiles.

faustcheck knows nothing of a project until it is told: a project calls
`configure` once, before its scripts use the other modules, and they read the
configuration when they run (`get()`), not when they are imported.

    import faustcheck
    faustcheck.configure(root=ROOT, includes=[ROOT, ROOT / "dx7"],
                         sources=["*.lib", "dx7/*.lib"], tests="tests/*.dsp",
                         arch=ROOT / "arch" / "precision_arch.cpp",
                         build_dir=ROOT / "tests" / "build-precision",
                         faustprobe="c++")

A port that renders with faust-rs gives `faustprobe="rust"`; one that takes
whichever faustprobe it finds, `"any"`. A command line (`python -m faustcheck`)
configures from its case file instead (`faustcheck.cases`).
"""

import os

IMPLEMENTATIONS = ("c++", "rust", "typescript", "any")


class Project:
    """ROOT: the directory faust runs from and paths are shown relative to.
    INCLUDES: the -I directories, in order (default: ROOT). SOURCES: globs, relative
    to ROOT, of the files whose change invalidates an AOT build (default: *.lib).
    TESTS: the glob, relative to ROOT, of the test files (default: tests/*.dsp).
    ARCH: the architecture file of the AOT builds (none: no AOT build).
    BUILD_DIR: the default build directory (default: ROOT/build). FAUSTPROBE: the
    implementation of faustprobe the renders need (`c++`, `rust`, `typescript`, `any`)."""

    def __init__(self, root, includes=None, sources=("*.lib",), tests="tests/*.dsp", arch=None,
                 build_dir=None, faustprobe="any"):
        if faustprobe not in IMPLEMENTATIONS:
            raise ValueError(f"faustprobe={faustprobe!r}: expected one of {', '.join(IMPLEMENTATIONS)}")
        self.root = os.path.abspath(str(root))
        self.includes = [os.path.abspath(str(i)) for i in (includes or [self.root])]
        self.sources = list(sources)
        self.tests = tests
        self.arch = os.path.abspath(str(arch)) if arch else None
        self.build_dir = os.path.abspath(str(build_dir)) if build_dir else os.path.join(self.root, "build")
        self.faustprobe = faustprobe

    def include_options(self):
        """The -I options of faust and faustprobe."""
        out = []
        for d in self.includes:
            out += ["-I", d]
        return out

    def rel(self, path):
        """PATH relative to the root, as reports show it."""
        return os.path.relpath(str(path), self.root)


_current = None


def configure(root, **options):
    """Make ROOT, with OPTIONS (see Project), the project checked. Returns it."""
    global _current
    _current = Project(root, **options)
    return _current


def get():
    """The configured project; the current directory, with the defaults, when none was."""
    global _current
    if _current is None:
        _current = Project(os.getcwd())
    return _current
