"""python -m faustcheck SUITE CASES.json: a generic check over the cases of a project.

    python -m faustcheck extremes faustcheck.json [-k REGEX] [--json FILE] [--write-baseline]
    python -m faustcheck jumps    faustcheck.json
    python -m faustcheck reinit   faustcheck.json
    python -m faustcheck long     faustcheck.json [--seconds 120 --rate 192000]
    python -m faustcheck sr       faustcheck.json [--rates 44100,96000,192000] [--noise keep]
    python -m faustcheck precision faustcheck.json [--rates 44100,48000,96000,192000] [--input zero]
    python -m faustcheck list     faustcheck.json

The case file (faustcheck.cases) gives the programs, the -I directories, the
faustprobe they need and the baseline of each suite; faustcheck.suites
describes what each suite renders and judges. A deviation the baseline does
not accept fails (exit status 1), an entry no longer needed is listed;
--write-baseline records the current deviations, the reasons already written
kept, the new ones to be explained.
"""

import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
import tempfile
import time

from . import baseline, cases, harness, runner, suites

SUITES = ("extremes", "jumps", "reinit", "long", "sr", "precision", "list")


def _options(p, suite):
    if suite in ("extremes", "jumps"):
        p.add_argument("--rates", default="44100,192000", help="comma-separated sample rates")
        p.add_argument("--seconds", type=float, default=1.0)
        p.add_argument("--growth", type=float, default=100.0,
                       help="the peak a setting may reach, in times the larger of 1 and the default's"
                            + (" and the held bounds'" if suite == "jumps" else ""))
    if suite == "jumps":
        p.add_argument("--block", type=int, default=512)
        p.add_argument("--together", dest="alone", action="store_false", default=True,
                       help="the controls jumping together only, not each alone: one compilation per "
                            "rate instead of one per control (a case's options: {\"alone\": false})")
    elif suite == "reinit":
        p.add_argument("--seconds", type=float, default=1.0)
        p.add_argument("--block", type=int, default=512)
    elif suite == "long":
        p.add_argument("--rate", type=int, default=192000)
        p.add_argument("--seconds", type=int, default=120)
        p.add_argument("--warmup", type=int, default=2, help="seconds of the reference peak")
        p.add_argument("--growth", type=float, default=100.0)
        p.add_argument("--drift", type=float, default=1e-2,
                       help="relative RMS gap per second between -single and -double")
        p.add_argument("--early", type=int, default=8,
                       help="seconds after the warm-up whose gap the later ones are compared with")
        p.add_argument("--floor", type=float, default=1e-5, help="RMS below which a second is silence")
        p.add_argument("--timeout", type=int, default=1800, help="seconds per render")
    elif suite == "sr":
        p.add_argument("--rates", default=",".join(map(str, suites.SR_RATES)),
                       help="comma-separated sample rates, the first one the reference")
        p.add_argument("--seconds", type=float, default=suites.SR_SECONDS)
        p.add_argument("--noise", choices=("multisine", "keep"), default="multisine",
                       help="no.noise and no.multinoise: the same multisine at every rate (default), "
                            "or the library's, another sequence at each rate")
        p.add_argument("--input", choices=("noise", "zero"), default="noise",
                       help="the inputs: another pattern of the multisine (default), or zero")
    elif suite == "precision":
        p.add_argument("--rates", default=",".join(map(str, suites.PRECISION_RATES)),
                       help="comma-separated sample rates")
        p.add_argument("--seconds", type=float, default=suites.PRECISION_SECONDS)
        p.add_argument("--threshold", type=float, default=suites.PRECISION_THRESHOLD,
                       help="the largest level gap between -single and -double accepted without a "
                            "baseline entry")
        p.add_argument("--input", choices=("noise", "zero"), default="noise",
                       help="the inputs: the multisine of sr (default), or zero")
    if suite in ("extremes", "jumps", "reinit"):
        p.add_argument("--precision", choices=("single", "double"), default="single")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in SUITES:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    suite = argv[0]
    p = argparse.ArgumentParser(prog=f"python -m faustcheck {suite}")
    p.add_argument("cases", help="the case file of the project (faustcheck.cases)")
    p.add_argument("-k", "--filter", help="regex on case names")
    p.add_argument("-j", "--jobs", type=int, default=None)
    p.add_argument("--faustprobe", help="the faustprobe to use (default: found as the case file says)")
    p.add_argument("--faust", default="faust", help="faust, which lists the controls (faust -json)")
    p.add_argument("--json", help="write every result to this file")
    p.add_argument("--baseline", help="the baseline file (default: the case file's)")
    p.add_argument("--write-baseline", action="store_true",
                   help="record the current deviations as accepted (all cases)")
    _options(p, suite)
    # the case file's options are defaults the command line overrides
    pre = p.parse_known_args(argv[1:])[0]
    conf, all_cases = cases.load(pre.cases)
    p.set_defaults(**conf.get("options", {}).get(suite, {}))
    args = p.parse_args(argv[1:])
    if args.jobs is None:
        args.jobs = os.cpu_count()
    if args.write_baseline and args.filter:
        p.error("--write-baseline needs a run over all cases")
    selected = [c for c in all_cases if not args.filter or re.search(args.filter, c.name)]
    for c in all_cases:
        for s in c.options:
            if s not in SUITES:
                p.error(f"case {c.name}: options of an unknown suite {s}")
        try:
            _case_args(c, suite, args)
        except ValueError as e:
            p.error(str(e))
    if suite == "list":
        for c in selected:
            print(f"{c.name}\t{c[0]}\t{c[1]}")
        return 0
    args.aot = False
    args.probe, why = harness.find(args.faustprobe)
    if why:
        print(f"faustcheck {suite}: {why}", file=sys.stderr)
        return 2
    if suite in ("extremes", "jumps", "sr", "precision"):
        args.rates = [int(r) for r in str(args.rates).split(",")]
    args.baseline = args.baseline or cases.baseline_path(conf, suite)
    t0 = time.time()
    if suite == "long":
        return _long(selected, args, t0)
    if suite == "sr":
        return _sr(selected, args, t0)
    if suite == "precision":
        return _precision(selected, args, t0)

    check = {"extremes": suites.extremes, "jumps": suites.jumps, "reinit": suites.reinit}[suite]

    def named(case, a):
        res = check(case, _case_args(case, suite, a))
        res["test"] = case.name
        return res

    entries = baseline.accepted(args.baseline)
    if suite in ("extremes", "jumps"):
        setting, where = (lambda k: k.split("@")[0]), (lambda k, r: f"{r.get('what', '')} at {k.split('@')[1]} Hz")
    else:
        setting, where = (lambda k: k), (lambda k, r: k)
    results, failures, stale = runner.run(selected, named, args, entries, setting, where)
    runner.finish(args, results, failures, stale, entries,
                  {"suite": suite, "renderer": harness.describe(args)},
                  f"Accepted deviations of `python -m faustcheck {suite}`, each with its reason.",
                  setting)
    runs = sum(len(r.get("runs", {})) for r in results)
    skipped = sum(1 for r in results for run in r.get("runs", {}).values() if "skip" in run)
    print(f"\n[{suite}] {len(selected)} cases, {runs} runs by {harness.describe(args)} in "
          f"{time.time() - t0:.0f} s: {len(set(failures))} failed"
          + (f", {skipped} not judged ({'a held bound' if suite == 'jumps' else 'a render'} not finite)"
             if skipped else ""))
    return runner.exit_status(failures, args)


def _case_args(case, suite, args):
    """ARGS with CASE's own options of SUITE (the case file's `options` of a case)."""
    own = case.options.get(suite)
    if not own:
        return args
    unknown = set(own) - set(vars(args))
    if unknown:
        raise ValueError(f"case {case.name}: unknown option(s) of {suite}: {', '.join(sorted(unknown))}")
    return argparse.Namespace(**{**vars(args), **own})


def _long(selected, args, t0):
    results = {}
    with cf.ThreadPoolExecutor(args.jobs) as pool:
        for case, (_, found) in zip(selected, pool.map(lambda c: suites.long(c, _case_args(c, "long", args)),
                                                       selected)):
            results[case.name] = found
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1, sort_keys=True)
    old = baseline.load(args.baseline)
    if args.write_baseline:
        new = baseline.write_kinds(args.baseline, results, old)
        print(f"[long] baseline written: {len(new)} entries ({args.baseline})")
        return 0
    problems, stale = baseline.judge_kinds(results, old, args.baseline)
    for line in problems + stale:
        print(f"[long] {line}")
    failed = sum(1 for f in results.values() if f)
    summary = (f"{len(selected)} cases, {failed} with a failure, accepted {baseline.count_kinds(old)}, "
               f"by {harness.describe(args)} in {time.time() - t0:.0f} s")
    if problems or stale:
        print(f"[long] FAILED ({len(problems)} new, {len(stale)} stale; {summary})")
        return 1
    print(f"[long] OK ({summary})")
    return 0


def _sr(selected, args, t0):
    """The sr suite: the multisine noise prepared and checked once, then the runner's
    verdicts, a deviation being the run of its key ({key: {"fail"}})."""
    with tempfile.TemporaryDirectory() as tmp:
        args.noise_dir = None
        if args.noise == "multisine":
            try:
                args.noise_dir = suites.noise_dir(suites.noise_source(args.faust), tmp)
            except (RuntimeError, ValueError, OSError) as e:
                print(f"faustcheck sr: {e}; or --noise keep", file=sys.stderr)
                return 2
            why = suites.noise_check(args.probe, args.noise_dir)
            if why:
                print(f"faustcheck sr: {why}; or --noise keep", file=sys.stderr)
                return 2

        def named(case, a):
            res = suites.sr(case, _case_args(case, "sr", a))
            res["test"] = case.name
            res["runs"] = {key: {"fail": msg} for key, msg in res.get("found", {}).items()}
            return res

        entries = baseline.accepted(args.baseline)
        results, failures, stale = runner.run(selected, named, args, entries)
    skipped = {r["test"]: r["skip"] for r in results if "skip" in r}
    for name, why in skipped.items():
        print(f"[sr] {name}: not judged, {why}")
    # a case not judged keeps its entries: they are not known to be stale
    stale = [line for line in stale if line.split(": ")[0] not in skipped]
    runner.finish(args, results, failures, stale, entries,
                  {"suite": "sr", "renderer": harness.describe(args), "rates": args.rates,
                   "seconds": args.seconds, "noise": args.noise, "input": args.input},
                  "Accepted deviations of `python -m faustcheck sr`, each with its reason.",
                  reason=lambda run, why: baseline.TODO.format(why))
    print(f"\n[sr] {len(selected)} cases at {', '.join(map(str, args.rates))} Hz by {harness.describe(args)} "
          f"in {time.time() - t0:.0f} s: {len(set(failures))} failed"
          + (f", {len(skipped)} not judged (silent, not finite or not rendered)" if skipped else ""))
    return runner.exit_status(failures, args)


def _precision(selected, args, t0):
    """The precision suite: faustlibraries' check_precision.py verdict and baseline format
    (faustcheck.suites.precision_baseline)."""
    old = baseline.load(args.baseline)
    results, failures, stale = [], [], []
    with cf.ThreadPoolExecutor(args.jobs) as pool:
        for case, res in zip(selected, pool.map(
                lambda c: suites.precision(c, _case_args(c, "precision", args)), selected)):
            res["test"] = case.name
            res["verdict"], res["reason"] = suites.precision_verdict(res, _case_args(case, "precision", args), old)
            results.append(res)
            if res["verdict"] not in ("ok", "expected"):
                failures.append(case.name)
                print(f"[fail] {case.name} ({res['file']}): {res['verdict']}, {res['reason']}", flush=True)
            elif res["verdict"] == "ok":
                stale += [f"{case.name}: {what}" for what in suites.precision_stale(res, old)]
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"suite": "precision", "renderer": harness.describe(args), "rates": args.rates,
                       "seconds": args.seconds, "threshold": args.threshold, "input": args.input,
                       "results": results}, f, indent=1)
    if args.write_baseline:
        baseline.dump(args.baseline, suites.precision_baseline(
            results, old, args, "Accepted single/double precision debt of `python -m faustcheck precision`: "
            "`expected`, the cases whose outputs differ by definition, each with its reason; `nonfinite`, "
            "the rates where -single may be non-finite; `level`, the worst level gap accepted (x margin)."))
    elif stale:
        baseline.print_stale(stale, args.baseline)
    print(f"\n[precision] {len(selected)} cases at {', '.join(map(str, args.rates))} Hz by "
          f"{harness.describe(args)} in {time.time() - t0:.0f} s: {len(failures)} failed")
    return runner.exit_status(failures, args)


if __name__ == "__main__":
    sys.exit(main())
