"""python -m faustcheck SUITE CASES.json: a generic check over the cases of a project.

    python -m faustcheck extremes faustcheck.json [-k REGEX] [--json FILE] [--write-baseline]
    python -m faustcheck extremes faustcheck.json --input noise --random 60
    python -m faustcheck jumps    faustcheck.json
    python -m faustcheck reinit   faustcheck.json
    python -m faustcheck long     faustcheck.json [--seconds 120 --rate 192000]
    python -m faustcheck sr       faustcheck.json [--rates 44100,96000,192000] [--noise keep]
    python -m faustcheck precision faustcheck.json [--rates 44100,48000,96000,192000] [--input zero]
    python -m faustcheck pitch    faustcheck.json [--notes 55,62,69~71] [--cents 30]
    python -m faustcheck clicks   faustcheck.json [--db 26] [--controls REGEX]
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
import threading
import time

from . import baseline, cases, harness, runner, suites

SUITES = ("extremes", "jumps", "reinit", "long", "sr", "precision", "pitch", "clicks", "list")


def _options(p, suite):
    if suite in ("extremes", "jumps"):
        p.add_argument("--rates", default="44100,192000", help="comma-separated sample rates")
        p.add_argument("--seconds", type=float, default=1.0)
        p.add_argument("--growth", type=float, default=100.0,
                       help="the peak a setting may reach, in times the larger of 1 and the default's"
                            + (" and the held bounds'" if suite == "jumps" else ""))
    if suite == "extremes":
        p.add_argument("--random", type=int, default=0, metavar="N",
                       help="N more settings, every control at one of its bounds, drawn at random (the same "
                            "ones at each run); all the combinations when there are no more than N (default: 0)")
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
    elif suite == "pitch":
        p.add_argument("--rates", default="44100,192000", help="comma-separated sample rates")
        p.add_argument("--notes", help="MIDI keys, separated by commas, slurred by ~: 55,62,69~71 (default: five "
                                       "across the range of the note control, one slurred)")
        p.add_argument("--seconds", type=float, default=1.5, help="seconds of each note")
        p.add_argument("--gap", type=float, default=0.5, help="seconds of rest before each note not slurred")
        p.add_argument("--note", help="the control that asks for a note (default: freq, else key, of a "
                                      "program that has a gate)")
        p.add_argument("--note-unit", choices=("hz", "midi"), help="its unit (default: midi for a label key or "
                                                                   "note, else hz)")
        p.add_argument("--gate", help="the control pressed during a note (default: gate, if there is one)")
        p.add_argument("--asked", help="a bargraph of the pitch asked at each moment, vibrato and slides included; "
                                       "0: none (default: the note control)")
        p.add_argument("--asked-unit", choices=("hz", "midi"), help="its unit (default: as --note-unit)")
        p.add_argument("--voices", help="a bargraph of the number of notes that sound: a moment with several is "
                                        "not judged")
        p.add_argument("--output", type=int, help="the output followed (default: the loudest)")
        p.add_argument("--settings", type=json.loads,
                       help='JSON, the settings to play the notes with: {"default": {}, "hard": {"pressure": 100}}')
        p.add_argument("--at", type=json.loads,
                       help='JSON, what moves during every note, in seconds from its start: '
                            '[[0.8, {"bow_change": 1}], [0.9, {"bow_change": 0}]]; a button starts a part of its own')
        p.add_argument("--cents", type=float, default=30.0, help="the largest gap to the pitch asked")
        p.add_argument("--start", type=float, default=0.06,
                       help="seconds a note may take to reach the pitch asked (or 5 periods, if longer)")
        p.add_argument("--held", type=float, default=0.02,
                       help="the share of the held part that may be off the pitch asked or without a clear one")
        p.add_argument("--clarity", type=float, default=0.2,
                       help="the difference from one period to the next of a clear pitch (0: none; 0.2: that of a "
                            "noise 6 dB under the tone)")
    elif suite == "clicks":
        p.add_argument("--rates", default="48000", help="comma-separated sample rates")
        p.add_argument("--seconds", type=float, default=2.0, help="of each render: a jump in each eighth but the first")
        p.add_argument("--input", default="sine:443.7",
                       help="the inputs, as faustprobe's --in: a smooth sound, for a click to show")
        p.add_argument("--db", type=float, default=26.0,
                       help="the largest jump of the samples accepted, against those from 2 to 50 ms around it (less "
                            "for a bright sound: what a step of half its level reads)")
        p.add_argument("--controls", help="regex on the paths of the controls judged (default: all)")
        p.add_argument("--hold", type=json.loads,
                       help='JSON, controls held at a value during the renders: {"wet": 1, "bypass": 0}')
    if suite in ("extremes", "jumps", "reinit", "long"):
        p.add_argument("--input", default="zero",
                       help="the inputs: zero (default), under which an effect is silent and not judged; noise, a "
                            "white noise; or what faustprobe's --in takes (impulse, sine:440, file:PATH from the "
                            "root of the project...)")
    if suite in ("extremes", "jumps", "reinit", "pitch", "clicks"):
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
    args.probe, why = harness.find(args.faustprobe, suite=suite)
    if why:
        print(f"faustcheck {suite}: {why}", file=sys.stderr)
        return 2
    if suite in ("extremes", "jumps", "sr", "precision", "pitch", "clicks"):
        args.rates = [int(r) for r in str(args.rates).split(",")]
    args.baseline = args.baseline or cases.baseline_path(conf, suite)
    t0 = time.time()
    if suite == "long":
        return _long(selected, args, t0)
    if suite == "sr":
        return _sr(selected, args, t0)
    if suite == "precision":
        return _precision(selected, args, t0)
    if suite == "pitch":
        return _pitch(selected, args, t0)
    if suite == "clicks":
        return _clicks(selected, args, t0)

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
    unknown, silences = _unjudged(results, entries), 0
    for r in results:
        why = [run["skip"] for run in r["runs"].values() if run.get("skip", "").startswith("silent")]
        if why:
            silences += len(why)
            count = "" if len(why) == len(r["runs"]) else f"{len(why)} of {len(r['runs'])} runs "
            print(f"[{suite}] {r['test']}: {count}not judged, {why[0]}")
        unknown.update(f"{r['test']}: {s}" for s in suites.unjudged(entries.get(r["test"], {}), r))
    runner.finish(args, results, failures, stale, entries,
                  {"suite": suite, "renderer": harness.describe(args), "input": args.input},
                  f"Accepted deviations of `python -m faustcheck {suite}`, each with its reason.",
                  setting, unknown=unknown)
    runs = sum(len(r.get("runs", {})) for r in results)
    skipped = sum(1 for r in results for run in r.get("runs", {}).values() if "skip" in run) - silences
    print(f"\n[{suite}] {len(selected)} cases, {runs} runs by {harness.describe(args)} in "
          f"{time.time() - t0:.0f} s: {len(set(failures))} failed"
          + (f", {skipped} not judged ({'a held bound' if suite == 'jumps' else 'a render'} not finite)"
             if skipped else "")
          + (f", {silences} not judged (silent)" if silences else ""))
    return runner.exit_status(failures, args)


def _unjudged(results, entries, skipped=()):
    """The entries of the cases that a run did not judge at all, those in SKIPPED and those
    in error (not compiled...), as runner.finish takes them: `CASE: SETTING`."""
    names = set(skipped) | {r["test"] for r in results if "error" in r}
    return {f"{name}: {s}" for name in names for s in entries.get(name, {})}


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
    def check(case):
        """(what suites.long finds, why the case is not judged or None)."""
        own, silences = _case_args(case, "long", args), []

        def render(spec, precision, a):
            rows, err = suites.long_rows(spec, precision, a)
            silences.append(None if err else suites.long_silent(spec, rows, a))
            return rows, err

        found = suites.long(case, own, render)[1]
        return found, silences[0] if not found and all(silences) else None

    results, skipped = {}, {}
    with cf.ThreadPoolExecutor(args.jobs) as pool:
        for case, (found, why) in zip(selected, pool.map(check, selected)):
            results[case.name] = found
            if why:
                skipped[case.name] = why
                print(f"[long] {case.name}: not judged, {why}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({name: {**found, "skip": skipped[name]} if name in skipped else found
                       for name, found in results.items()}, f, indent=1, sort_keys=True)
    old = baseline.load(args.baseline)
    if args.write_baseline:
        # a case not judged keeps its entry, as one not scanned
        new = baseline.write_kinds(args.baseline, {n: f for n, f in results.items() if n not in skipped}, old)
        print(f"[long] baseline written: {len(new)} entries ({args.baseline})")
        return 0
    problems, stale = baseline.judge_kinds(results, old, args.baseline)
    # a case not judged keeps its entry: it is not known to be stale
    stale = [line for line in stale if line.split(": ")[0] not in skipped]
    for line in problems + stale:
        print(f"[long] {line}")
    failed = sum(1 for f in results.values() if f)
    summary = (f"{len(selected)} cases, {failed} with a failure, "
               + (f"{len(skipped)} not judged (silent), " if skipped else "")
               + f"accepted {baseline.count_kinds(old)}, "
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
    runner.finish(args, results, failures, stale, entries,
                  {"suite": "sr", "renderer": harness.describe(args), "rates": args.rates,
                   "seconds": args.seconds, "noise": args.noise, "input": args.input},
                  "Accepted deviations of `python -m faustcheck sr`, each with its reason.",
                  reason=lambda run, why: baseline.TODO.format(why),
                  unknown=_unjudged(results, entries, skipped))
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


def _pitch(selected, args, t0):
    """The pitch suite: the runner's verdicts, then a line per case that says how its notes
    were on the average and what was not judged."""
    def named(case, a):
        res = suites.pitch(case, _case_args(case, "pitch", a))
        res["test"] = case.name
        return res

    entries = baseline.accepted(args.baseline)
    setting = lambda key: key.split("@")[0]
    results, failures, stale = runner.run(selected, named, args, entries, setting,
                                          lambda key, r: f"{r.get('what', key)} at {key.split('@')[1]} Hz")
    skipped = {r["test"]: r["skip"] for r in results if "skip" in r}
    for r in results:
        if "skip" in r:
            print(f"[pitch] {r['test']}: not judged, {r['skip']}")
        elif r["parts"]:
            print(f"[pitch] {r['test']}: {suites.pitch_summary(r)}")
    runner.finish(args, results, failures, stale, entries,
                  {"suite": "pitch", "renderer": harness.describe(args), "rates": args.rates,
                   "cents": args.cents, "start": args.start, "held": args.held, "clarity": args.clarity},
                  "Accepted deviations of `python -m faustcheck pitch`, each with its reason.",
                  setting, reason=lambda run, why: baseline.TODO.format(why),
                  unknown=_unjudged(results, entries, skipped))
    print(f"\n[pitch] {len(selected)} cases at {', '.join(map(str, args.rates))} Hz by {harness.describe(args)} "
          f"in {time.time() - t0:.0f} s: {len(set(failures))} failed"
          + (f", {len(skipped)} not judged" if skipped else ""))
    return runner.exit_status(failures, args)


def _clicks(selected, args, t0):
    """The clicks suite: the runner's verdicts, then a line per case that says which controls
    were not judged and why."""
    args.slots = threading.BoundedSemaphore(args.jobs)

    def named(case, a):
        res = suites.clicks(case, _case_args(case, "clicks", a))
        res["test"] = case.name
        return res

    entries = baseline.accepted(args.baseline)
    setting = lambda key: key.rsplit("@", 1)[0]
    results, failures, stale = runner.run(selected, named, args, entries, setting,
                                          lambda key, r: f"{r['what']} at {key.rsplit('@', 1)[1]} Hz")
    unknown = _unjudged(results, entries, [r["test"] for r in results if "skip" in r])
    for r in results:
        if "skip" in r:
            print(f"[clicks] {r['test']}: not judged, {r['skip']}")
        elif r["runs"]:
            print(f"[clicks] {r['test']}: {suites.clicks_summary(r)}")
            unknown.update(f"{r['test']}: {setting(k)}" for k, run in r["runs"].items() if "skip" in run)
    runner.finish(args, results, failures, stale, entries,
                  {"suite": "clicks", "renderer": harness.describe(args), "rates": args.rates,
                   "seconds": args.seconds, "input": args.input, "db": args.db},
                  "Accepted deviations of `python -m faustcheck clicks`, each with its reason.",
                  setting, reason=lambda run, why: baseline.TODO.format(why), unknown=unknown)
    runs = [run for r in results for run in r["runs"].values()]
    skipped = sum("skip" in run for run in runs)
    print(f"\n[clicks] {len(selected)} cases, {len(runs)} controls at {', '.join(map(str, args.rates))} Hz by "
          f"{harness.describe(args)} in {time.time() - t0:.0f} s: {len(set(failures))} failed"
          + (f", {skipped} controls not judged" if skipped else ""))
    return runner.exit_status(failures, args)


if __name__ == "__main__":
    sys.exit(main())
