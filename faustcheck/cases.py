"""The case file of a project: what `python -m faustcheck` checks, and how.

A JSON file, its paths relative to its own directory (the project's root):

    {
     "comment": "what these cases are",
     "includes": ["faust", "../faustlibraries"],
     "faustprobe": "rust",
     "tests": "faust/*_tests.dsp",
     "cases": [
      {"dsp": "faust/voice.dsp"},
      {"dsp": "faust/fx.dsp", "process": "chorus", "name": "chorus",
       "options": {"jumps": {"alone": false}}}
     ],
     "baselines": {"extremes": "tests/extremes-baseline.json"},
     "options": {"long": {"seconds": 60, "rate": 96000}}
    }

- `includes`: the -I directories (default: the root);
- `faustprobe`: the implementation the renders need, `c++`, `rust`,
  `typescript` or `any` (default);
- `tests`: a glob of test files whose `*_test` definitions are cases, as in
  faustlibraries' tests/*.dsp;
- `cases`: programs given one by one: `dsp`, `process` (the definition given
  to -pn, default `process`), `name` (what reports and baselines call it,
  default: the process name, or the file's stem for `process`), `options`
  (this case's own options of a suite, over the file's `options`: with the
  option's name as `python -m faustcheck SUITE --help` gives its dest);
- `baselines`: the baseline file of each suite (default:
  `SUITE-baseline.json` at the root);
- `options`: the defaults of a suite's options (`--seconds`...), which its
  command line still overrides.

Every name is unique: a baseline is keyed by it.
"""

import json
import os

from . import project, specs


class Case(tuple):
    """(dsp, process): the spec faustcheck's modules take, with a NAME for the reports."""

    def __new__(cls, dsp, process, name, options=None):
        case = super().__new__(cls, (dsp, process))
        case.name = name
        case.options = options or {}
        return case


def load(path):
    """Read the case file PATH, configure the project it describes, and return (its
    settings as a dict, the cases in order)."""
    path = os.path.abspath(path)
    root = os.path.dirname(path)
    with open(path) as f:
        conf = json.load(f)
    unknown = set(conf) - {"comment", "includes", "faustprobe", "tests", "cases", "baselines", "options"}
    if unknown:
        raise ValueError(f"{path}: unknown key(s) {', '.join(sorted(unknown))}")
    at = lambda p: os.path.normpath(os.path.join(root, p))
    project.configure(root, includes=[at(p) for p in conf.get("includes", ["."])],
                      tests=conf.get("tests", "tests/*.dsp"), faustprobe=conf.get("faustprobe", "any"),
                      build_dir=os.path.join(root, "build"))
    cases = []
    if "tests" in conf:
        for dsp, name in specs.select([]):
            cases.append(Case(dsp, name, name))
    for c in conf.get("cases", []):
        dsp = at(c["dsp"])
        process = c.get("process", "process")
        default = os.path.splitext(os.path.basename(dsp))[0] if process == "process" else process
        unknown = set(c) - {"dsp", "process", "name", "options"}
        if unknown:
            raise ValueError(f"{path}: case {c['dsp']}: unknown key(s) {', '.join(sorted(unknown))}")
        cases.append(Case(dsp, process, c.get("name", default), c.get("options")))
    names = [c.name for c in cases]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise ValueError(f"{path}: case names given twice: {', '.join(twice)} (give each a `name`)")
    conf["baselines"] = {suite: at(p) for suite, p in conf.get("baselines", {}).items()}
    return conf, cases


def baseline_path(conf, suite):
    """The baseline file of SUITE."""
    return conf["baselines"].get(suite) or os.path.join(project.get().root, f"{suite}-baseline.json")
