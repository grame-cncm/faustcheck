# Agent instructions for faustcheck

faustcheck is the Python package of checks shared by the projects that write
Faust code: the Faust standard libraries (faustlibraries, its first user,
where it was born in December 2026) and the ports of instruments and effects
to Faust. The package is the product; its users are other repositories, whose
verdicts must not move when it changes.

This file is the operational summary. `README.md` describes the package and
its modules, `docs/porting-method.md` what a port checks with it, and every
module starts with a docstring that says what it does and why: read the one
you change.

## Commands

```bash
python -m unittest discover -s tests       # unit tests; the suites run on examples/ when a faustprobe is found
python -m faustcheck list     examples/faustcheck.json
python -m faustcheck extremes examples/faustcheck.json [--faustprobe PATH]
python -m faustcheck jumps    examples/faustcheck.json
python -m faustcheck reinit   examples/faustcheck.json
python -m faustcheck long     examples/faustcheck.json --seconds 12
python -m faustcheck sr       examples/faustcheck.json
python -m faustcheck precision examples/faustcheck.json
python -m faustcheck pitch    examples/faustcheck.json
python -m faustcheck clicks   examples/faustcheck.json     # a faustprobe of 23 December 2026 or later
python3 -m pip install -e .                # how the projects install it (Xcode's Python 3.9: --user --no-build-isolation)
```

The tests skip the suites, saying why, when no faustprobe of December 2026
is found. Run them with each implementation you can reach:
`FAUSTPROBE_CPP=…/faust/tools/faustprobe/faustprobe` (the C++ port),
`FAUSTPROBE=…/faust-rs/target/release/faustprobe` (faust-rs), `--faustprobe
…/faustprobe/bin/faustprobe.js` (the TypeScript port, after `npm run build`
there).

## Rules

1. **Keep the verdicts of the projects that use it.** A change that could
   move a verdict (a module the suites or faustlibraries' scripts call, a
   default, a message they parse) is checked in faustlibraries: record the
   output and the `--json` report of each `make` target that uses the
   package (`check-extremes`, `check-reinit`, `check-jumps`, `check-weak`,
   `check-precision`, `check-long`, `check-sr`, `check-tuning`,
   `check-osc-claims`, `check-filter-claims`) before the change and after,
   and compare them; report the comparison in the commit message. A change
   meant to move a verdict says so, and which.
2. **Nothing project-specific in the modules.** A module reads the project
   from `project.get()` when it runs, never at import, and never names
   faustlibraries' paths (`dx7/`, `arch/precision_arch.cpp`, `tests/*.dsp`):
   the project gives them to `configure()` or in its case file. A label or a
   message that faustlibraries' reports already show keeps its wording
   (`harness.LABELS`).
3. **Pure Python 3.9 and numpy.** Python 3.9 is the one of Xcode
   (`/usr/bin/python3`), which faustlibraries' scripts run with: no syntax
   or library newer than 3.9 (no `X | Y` types, no `match`). No other dependency; `faust`, faustprobe, the
   C++ compiler are found, not imported.
4. **faustprobe has three implementations** (faust-rs in Rust, the C++ port in
   `tools/faustprobe` of the Faust repository, the TypeScript port
   `@grame/faustprobe`), which answer the same options. faustcheck uses only
   what all three do; a faustprobe change goes into the three in the same
   batch, never into one for faustcheck's sake. An option the suites start
   to use goes into `harness._NEEDED`, so that an older faustprobe is
   refused with a message rather than failing in the middle of a run; one
   that a single suite uses, into `harness._NEEDED_BY`, so that an older
   faustprobe still runs the others.
5. **A suite is generic or it is not here.** A check moves into `suites`
   when it asks something of any Faust program and a second project needs
   it; a project's references, tolerances and cases stay in that project.
   A new suite comes with its option defaults in `__main__`, its unit tests
   on synthetic rows, a run on `examples/`, its line in README.md and in
   `docs/porting-method.md`.
6. **Baselines are accepted debt with a reason.** The two formats and their
   rule live in `baseline`: a deviation not accepted fails, an entry no
   longer needed is listed, `--write-baseline` keeps the written reasons and
   marks the new ones `TODO`. Never weaken the rule to make a project pass.
7. **Versioning**: raise `__version__` in `faustcheck/__init__.py`, the only
   place the version is written (`setup.cfg` reads it): MAJOR for a change a
   project must follow (an option, a default, a result format), MINOR for an
   addition, PATCH for a fix that keeps every verdict. A tag `vX.Y.Z` pushed
   to GitHub publishes it on PyPI (README.md, *Releasing*): tag only when the
   user asks.

## Git

- github.com/grame-cncm/faustcheck, published on PyPI. Commit only when the
  user asks; never push or tag on your own: a pushed tag is a release.
- Linear history: no merge commits; one commit per coherent change.
- Name the files you stage, never `git add -A` or `git commit -a`; never
  commit `build/`, `__pycache__/`, `*.egg-info/` or a report written by a run.
