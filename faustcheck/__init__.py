"""faustcheck: checks for Faust code, shared by the projects that write it.

Born in faustlibraries (scripts/faustcheck/, December 2026), where its
scripts decide what a library test must satisfy; what they share lives here,
one module per concern:

- `project`: the project checked (its root, -I directories, test files,
  architecture, the faustprobe it needs), given once by `configure`;
- `baseline`: the accepted-debt files in their two formats and their rule: a
  deviation the baseline does not accept fails, an entry no longer needed is
  listed, `--write-baseline` keeps the reasons already written;
- `runner`: the options, the thread pool, the verdict loop and the exit
  status of a script that checks every test;
- `specs`: the tests (`*_test` definitions of the project's test files, `-k`
  filter) and the symbols of faustlibraries' split JSON export;
- `build`: the AOT build of a test with the project's architecture (faust,
  then the C++ compiler), stamped with its commands and compiler versions;
- `tools`, `probe`: finding faust-rs's faustprobe, running it from a
  directory without libraries, reading its JSON, `.npy` and `--freqresp`;
- `harness`: a test rendered by faustprobe (any of its three
  implementations) with the schedule of faustlibraries' harnesses;
- `suites`: the generic checks, extremes, jumps, reinit, long, sr, precision,
  pitch and clicks;
- `cases`, `__main__`: a project's case file and `python -m faustcheck`;
- `metrics`: spectral peak, cents, RMS, alias ratio, the pitch near an asked one.

Pure Python with numpy. A change here is a change in every project that
uses it: it must keep their verdicts (README.md, *Changing faustcheck*).
"""

from .project import configure, get  # noqa: F401

__version__ = "0.7.1"
