"""The generic checks: what any Faust program can be asked, rendered by faustprobe.

Each suite takes a test, SPEC = (dsp file, process name given to -pn), and the
options of its command line (ARGS: an argparse namespace or anything with the
same attributes), and returns what it found. They are faustlibraries' checks
of December 2026, made independent of it: its check_extremes.py,
check_reinit.py and check_long.py --probe call them, and `python -m
faustcheck` runs them over the cases of a project (faustcheck.cases).

- `extremes`: the sliders and number entries all at their minimum, all at
  their maximum, then each alone at each bound, the others at their default:
  a non-finite output, or a peak beyond GROWTH times the larger of 1 and the
  default render's peak, fails. RANDOM more settings, all the controls at once,
  each at one of its bounds drawn at random: what two or three controls at
  opposite bounds do together, which the others cannot show. ARGS: probe,
  precision, rates, seconds, growth, faust, and random (default 0), input.
- `jumps`: the sliders and number entries jumping between their bounds during
  the render, at its eighths (default, max, min, max, min, max, min,
  default): all together, then each alone. A non-finite output fails, or a
  peak beyond GROWTH times the larger of 1, the default render's peak and the
  peaks of the renders held at the same bounds (those of `extremes`): a jump
  to a gain at its maximum raises the level as much as the held maximum does,
  an instability by orders of magnitude. A run whose held bounds are not
  finite is not judged (`extremes` reports it). ARGS: probe, precision,
  rates, seconds, block, growth, faust, and alone (default true; false: the
  controls jumping together only, one compilation per rate instead of one
  per control, for a program with hundreds of controls that takes minutes to
  compile), input.
- `reinit`: an instance initialized at R0, run, then initialized again at R
  must equal a fresh one at R, sample for sample (faustprobe --check
  reinit=R0), for the pairs of REINIT_PAIRS. ARGS: probe, precision,
  seconds, block, faust, input.
- `long`: minutes in -single and -double, analysed per second: a non-finite
  sample, a growth, subnormal outputs, or a single/double RMS gap that grows
  (drift). ARGS: probe, rate, seconds, warmup, growth, drift, early, floor,
  timeout, faust, input.
- `sr`: seconds in -double at each rate, no.noise and no.multinoise replaced
  by multisines (the same signal at every rate: noise_lib, given as the last
  -I), the inputs another multisine (noise_input) or zero; for each output,
  the shape and level of the octave bands of SR_BANDS and the times of the
  envelope must not move with the rate (sr_compare). faustlibraries'
  check_sr.py judges its AOT renders with sr_judge. ARGS: probe, rates,
  seconds, faust, noise_dir, input.
- `precision`: -single against -double at each rate, the inputs zero or the
  multisine of `sr`: an output that is not finite, or a level gap (the
  largest relative RMS gap of an output) beyond the threshold, fails, unless
  the baseline accepts it (precision_verdict, faustlibraries'
  check_precision.py, which judges its AOT builds the same way). ARGS:
  probe, rates, seconds, threshold, faust, input.
- `pitch`: notes across the range of the control that asks for them (`freq` in
  Hz, `key` in MIDI, or ARGS.note), each held for some seconds, then a rest,
  one slurred to the next; every 5 ms, the pitch played (metrics.pitch_near)
  against the one asked, that of the control or of a bargraph of the program
  (ARGS.asked). Each note is judged alone, its start (the time until the pitch
  asked is held) and its held part (the share of the time beyond ARGS.cents or
  without a clear pitch) apart: an average over notes, or a median over one,
  hides a string that loses its pitch for 60 ms at each stroke. Silence, what
  another note covers and moments when nothing is asked are not judged, and
  reported as such. ARGS: probe, precision, rates, notes, seconds, gap, note,
  note_unit, gate, asked, asked_unit, voices, output, settings, at, cents,
  start, held, clarity.
- `clicks`: each slider and number entry alone, jumping between its bounds
  while the program sounds (a sine on the inputs, the buttons held): the jump
  must make no click, that is no jump of the samples more than ARGS.db above
  those from 2 to 50 ms around it (faustprobe's descriptor `click`). A gain, a
  cutoff or a delay that is not smoothed reads 35 to 50 dB; through si.smoo, 21
  at most. For a brighter sound, whose own jumps hide more, the limit is what a
  step of half its level reads, 12 dB at least. What cannot be judged is said,
  never counted as smooth: a control that a note writes, that changes nothing,
  or whose sound is silent or too rough to show a click. ARGS: probe,
  precision, rates, seconds, input, db, controls, hold, jobs, and slots, a
  semaphore of as many renders at once over all the cases.

All but `pitch` and `clicks` use the schedule of faustcheck.harness (buttons and
checkboxes pressed until half the run). A render that is not finite with the
default controls is not judged by `extremes` and `reinit`: it is the business
of a precision check.

ARGS.input is what the inputs of `extremes`, `jumps`, `reinit` and `long` get
(excitation): zero, a white noise, or what faustprobe's --in takes. An effect whose
inputs are at zero is silent, and nothing it does wrong shows: a silent render
is said not to be judged (silent), never counted as good. A caller whose ARGS has
no `input` (the scripts of faustlibraries, written before it) gets inputs at zero
and the results it always had.
"""

import concurrent.futures as cf
import csv
import math
import os
import random
import re
import subprocess
import tempfile

import numpy as np

from . import harness, metrics, project

REINIT_PAIRS = [(48000, 48000), (44100, 192000), (192000, 44100)]


SILENT = 1e-5  # the level under which a render is silent: that of a second of `long` (--floor)


def _result(spec):
    dsp, name = spec
    return {"test": name, "file": project.get().rel(dsp), "runs": {}}


def excitation(args):
    """What faustprobe's --in gets for ARGS.input: `noise` is a white noise, the same at each
    render, another one on each input; a file is found from the root of the project (faustprobe
    runs in a temporary directory); anything else is given as it is."""
    given = getattr(args, "input", "zero")
    if given.startswith("file:"):
        return "file:" + os.path.join(project.get().root, given[len("file:"):])
    return "white:1" if given == "noise" else given


def silent(spec, args, *levels):
    """Why a render of LEVELS (its peak, and that of the render it is compared with) is not
    judged: nothing sounds in it. None when something does, or for a caller whose ARGS has
    no `input`."""
    if not hasattr(args, "input") or max(levels, default=0.0) >= SILENT:
        return None
    if args.input == "zero" and harness.inputs(spec, args):
        return "silent, its inputs at zero (--input noise gives them a sound)"
    return "silent"


# ---------------------------------------------------------------------------
# extremes


EXTREMES_NAMED = 8  # controls named in the readable name of a random setting


def extremes_settings(ctrls, count=0):
    """The control settings to render, with a readable name for each: CTRLS are
    (index, min, max, init, label) in the order of the user interface; COUNT settings of
    extremes_random come last."""
    s = [("min", "all at min"), ("max", "all at max")]
    if len(ctrls) > 1:
        for i, lo, hi, _, label in ctrls:
            s.append((f"min:{i}", f"{label} = {lo:g}"))
            s.append((f"max:{i}", f"{label} = {hi:g}"))
    for signs in extremes_random(len(ctrls), count):
        few = "+" if signs.count("+") <= signs.count("-") else "-"
        names = [c[4] for c, sign in zip(ctrls, signs) if sign == few]
        s.append((f"bounds:{signs}", f"{', '.join(names[:EXTREMES_NAMED])}"
                  + (f" and {len(names) - EXTREMES_NAMED} others" if len(names) > EXTREMES_NAMED else "")
                  + f" at {'max' if few == '+' else 'min'}, the rest at {'min' if few == '+' else 'max'}"))
    return s


def extremes_random(n, count):
    """COUNT settings of N controls, each at one of its bounds: a string of N signs, `+` the
    maximum and `-` the minimum, in the order of the user interface. Drawn at random, the
    same at every run, the first ones the same whatever COUNT; all of them when there are no
    more than COUNT. Never all at the same bound (`min` and `max`), never twice the same."""
    write = lambda bits: format(bits, f"0{n}b").replace("0", "-").replace("1", "+")
    last = 2 ** n - 1
    if count >= last - 1:
        return [write(bits) for bits in range(1, last)] if count > 0 else []
    rng, found = random.Random(1), {}
    while len(found) < count:
        bits = rng.getrandbits(n)
        if 0 < bits < last:
            found[write(bits)] = None
    return list(found)


def unjudged(entries, res):
    """The settings of RES (extremes, jumps, reinit) that the baseline's ENTRIES {setting:
    reason} may still accept, for this run did not judge them: the random ones it did not
    render (another --random), unless the number of controls has changed, and the silent ones."""
    rendered = {key.split("@")[0] for key in res["runs"]}
    unknown = {s for s in entries if s.startswith("bounds:") and s not in rendered
               and len(s) == len("bounds:") + res.get("controls", 0)}
    return unknown | {key.split("@")[0] for key, run in res["runs"].items()
                      if run.get("skip", "").startswith("silent")}


def _setting(key, ranged):
    """The value of each control of RANGED at the setting KEY (`min`, `max:3`, `bounds:+-+`)."""
    what, _, which = key.partition(":")
    if what == "bounds":
        return [c["max"] if sign == "+" else c["min"] for c, sign in zip(ranged, which)]
    return [c[what] if which in ("", str(i)) else c["init"] for i, c in enumerate(ranged)]


def _ranged(spec, args):
    """(every control of SPEC, its sliders and number entries with their exact init,
    min and max, those as CTRLS tuples (index, min, max, init, label))."""
    listed = harness.controls(spec, args)
    ranged = [c for c in listed if c["kind"] in ("slider", "nentry")]
    if ranged:
        ranged = harness.values(args.probe, spec, ranged, args.precision)
    ctrls = [(i, c["min"], c["max"], c["init"], c["path"].rsplit("/", 1)[-1]) for i, c in enumerate(ranged)]
    return listed, ranged, ctrls


def _held(spec, args, listed, ranged, keys, sr):
    """The peaks of the renders held at the settings KEYS (_setting) at rate SR,
    the default first, by one faustprobe --points run: [peak or None when not finite],
    or raises RuntimeError with the run's error."""
    frames = int(round(sr * args.seconds))
    with tempfile.TemporaryDirectory() as tmp:
        points = os.path.join(tmp, "settings.csv")
        with open(points, "w") as f:
            f.write(",".join(c["path"] for c in ranged) + "\n")
            f.write(",".join(repr(c["init"]) for c in ranged) + "\n")
            for key in keys:
                f.write(",".join(map(repr, _setting(key, ranged))) + "\n")
        doc, r = harness.run_json(args.probe, spec, [
            "--in", excitation(args), "--block", "512", "-n", str(frames), "--sr", str(sr),
            "--non-finite", "report", *harness.switches(listed, frames),
            "--points", points, "--reduce", "peak"], args.precision)
    if doc is None:
        raise RuntimeError(harness.error_of(r))
    return [None if out["non_finite"] is not None or not out["peak"] else max(float(v) for v in out["peak"])
            for out in doc["runs"]]


def extremes(spec, args):
    """The settings of SPEC: one faustprobe --points run per rate, its first row the
    default setting, then a row per setting. {"test", "file", "controls", "runs":
    {"KEY@RATE": {"what", "peak" | "fail" | "skip"}}}, or with "error"; a random setting has
    its "set" too, {path: value}."""
    res = _result(spec)
    try:
        listed, ranged, ctrls = _ranged(spec, args)
    except (RuntimeError, subprocess.TimeoutExpired) as e:
        res["error"] = str(e)
        return res
    res["controls"] = len(ctrls)
    if not ctrls:
        return res
    sets = extremes_settings(ctrls, getattr(args, "random", 0))
    for sr in args.rates:
        try:
            default, *peaks = _held(spec, args, listed, ranged, [key for key, _ in sets], sr)
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            res["error"] = str(e)
            return res
        if default is None:
            continue  # not finite with the default controls: a precision check judges it
        limit = args.growth * max(default, 1.0)
        for (key, what), peak in zip(sets, peaks):
            run = {"what": what}
            if key.startswith("bounds:"):
                run["set"] = {c["path"]: v for c, v in zip(ranged, _setting(key, ranged))}
            if peak is None:
                run["fail"] = "not finite"
            else:
                run["peak"] = peak
                why = silent(spec, args, peak, default)
                if why:
                    run["skip"] = why
                elif peak > limit:
                    run["fail"] = f"peak {peak:.3g} > {args.growth:g} x max(1, default {limit / args.growth:.3g})"
            res["runs"][f"{key}@{sr}"] = run
    return res


# ---------------------------------------------------------------------------
# jumps

# the bound of each eighth of a jump run: 0 the default, 1 the maximum, -1 the minimum
JUMP_BOUNDS = (0, 1, -1, 1, -1, 1, -1, 0)


def jumps_settings(ctrls, alone=True):
    """The jump runs of CTRLS (as extremes_settings takes them): (key, the held
    settings of the same bounds, readable name); each control alone too when
    ALONE."""
    s = [("jump", ("min", "max"), "all jumping")]
    if alone and len(ctrls) > 1:
        for i, lo, hi, _, label in ctrls:
            s.append((f"jump:{i}", (f"min:{i}", f"max:{i}"), f"{label} jumping {lo:g} .. {hi:g}"))
    return s


def jump_schedule(ranged, frames, only=None):
    """The faustprobe --at options of a jump run over FRAMES: at frame FRAMES * k // 8,
    the controls of RANGED (the ONLY-th alone when given) go to the bound of eighth k."""
    out = []
    for k in range(1, 8):
        for i, c in enumerate(ranged):
            if only in (None, i):
                v = c["init"] if JUMP_BOUNDS[k] == 0 else (c["max"] if JUMP_BOUNDS[k] > 0 else c["min"])
                out += ["--at", str(frames * k // 8), f"{c['path']}={v!r}"]
    return out


def jumps(spec, args):
    """The jump runs of SPEC at each rate: one faustprobe run per run, and one --points
    run for the default and the held bounds. {"test", "file", "controls", "runs":
    {"KEY@RATE": {"what", "peak" | "fail" | "skip" | "error"}}}, or with "error"."""
    res = _result(spec)
    try:
        listed, ranged, ctrls = _ranged(spec, args)
    except (RuntimeError, subprocess.TimeoutExpired) as e:
        res["error"] = str(e)
        return res
    res["controls"] = len(ctrls)
    if not ctrls:
        return res
    sets = jumps_settings(ctrls, getattr(args, "alone", True))
    held = sorted({h for _, bounds, _ in sets for h in bounds}, key=lambda h: (":" in h, h))
    for sr in args.rates:
        frames = int(round(sr * args.seconds))
        try:
            default, *peaks = _held(spec, args, listed, ranged, held, sr)
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            res["error"] = str(e)
            return res
        if default is None:
            continue  # not finite with the default controls: a precision check judges it
        peak_of = dict(zip(held, peaks))
        for key, bounds, what in sets:
            run = {"what": what}
            bounds = [peak_of[h] for h in bounds]
            if any(b is None for b in bounds):
                run["skip"] = "a held bound is not finite (extremes)"
                res["runs"][f"{key}@{sr}"] = run
                continue
            only = int(key.split(":")[1]) if ":" in key else None
            try:
                doc, r = harness.run_json(args.probe, spec, [
                    "--in", excitation(args), "--block", str(args.block), "-n", str(frames), "--sr", str(sr),
                    "--quiet", "--non-finite", "report", *harness.switches(listed, frames),
                    *jump_schedule(ranged, frames, only)], args.precision)
            except subprocess.TimeoutExpired as e:
                res["runs"][f"{key}@{sr}"] = {"what": what, "error": str(e)}
                continue
            if doc is None:
                res["runs"][f"{key}@{sr}"] = {"what": what, "error": harness.error_of(r)}
                continue
            out = doc["runs"][0]
            if out["non_finite"] is not None:
                at = out["non_finite"]["frame"]
                run["fail"] = f"not finite from frame {at} (segment {at * 8 // frames})"
            else:
                chans = out["channels"]
                top = max((c["peak"] for c in chans if c["peak"] is not None), default=0.0)
                ref = max([1.0, default] + bounds)
                run["peak"] = top
                why = silent(spec, args, top, default)
                if why:
                    run["skip"] = why
                elif top > args.growth * ref:
                    at = max((c for c in chans if c["peak"] is not None), key=lambda c: c["peak"])["peak_at"]
                    run["fail"] = (f"peak {top:.3g} (segment {at * 8 // frames}) > {args.growth:g} x "
                                   f"max(1, default {default:.3g}, held bounds "
                                   f"{', '.join(f'{b:.3g}' for b in bounds)})")
            res["runs"][f"{key}@{sr}"] = run
    return res


# ---------------------------------------------------------------------------
# clicks

# where in its eighth of the render jump k is, by the golden ratio: at equal steps, a sound of
# 220, 440 or 2000 Hz would be at the same phase at all of them, maybe where it crosses zero
CLICKS_PLACES = [0.3 + 0.1 * (k * 0.6180339887 % 1.0) for k in range(8)]
CLICKS_SILENT_DB = -60.0     # the peak under which nothing is heard
CLICKS_STEP_DB = 6.0         # the step that must show in a bright sound: half its level
CLICKS_LEAST_DB = 12.0       # the lowest limit: a noise reads up to 4 dB, a click from 6
CLICKS_NAMED = 8             # controls named in the summary of a case, per reason
CLICKS_NOTE = ("freq", "key", "note", "gain", "vel", "velocity", "gate")  # what a note writes


def clicks_names(ctrls):
    """The name of each of CTRLS in the reports: its label, or its path when others have it."""
    labels = [c["path"].rsplit("/", 1)[-1] for c in ctrls]
    return [label if labels.count(label) == 1 else c["path"] for label, c in zip(labels, ctrls)]


def clicks_schedule(c, frames):
    """How control C jumps in a render of FRAMES: (the --at options, the value before and
    after each jump). One jump in each eighth but the first, to the bounds of `jumps`."""
    values = [c["init"] if b == 0 else c["max"] if b > 0 else c["min"] for b in JUMP_BOUNDS]
    at = []
    for k in range(1, 8):
        at += ["--at", str(int(frames * (k + CLICKS_PLACES[k]) / 8)), f"{c['path']}={values[k]!r}"]
    return at, list(zip(values, values[1:]))


def clicks_shown(y):
    """What a step of the whole level of a sound would read, dB: its peak over its largest
    second difference, for the smoothest output of Y (frames x outputs). An edge of a
    sawtooth is twice its peak: -6 dB, no click can be told from it."""
    y = np.asarray(y, dtype=np.float64)
    peak, bend = np.abs(y).max(axis=0), np.abs(np.diff(y, 2, axis=0)).max(axis=0)
    heard = peak > 10.0 ** (CLICKS_SILENT_DB / 20.0)
    return float(20.0 * np.log10(np.max(peak[heard] / np.maximum(bend[heard], 1e-12)))) if heard.any() else math.inf


def clicks_judge(run, still, shown, moves, db):
    """The verdict on a control: RUN and STILL are {"click", "click-at", "sample-peak"}, a value
    per eighth, of the render where it jumps and of the one where nothing moves; SHOWN is
    clicks_shown of the latter, MOVES the (before, after) of each jump. {"click", "limit"} (the
    largest and the one accepted, dB), with "fail" or "skip" (why it is not judged)."""
    # JSON has no -inf: a silence is null
    read = lambda values: [-math.inf if v is None else v for v in values]
    click, peak, own = read(run["click"]), read(run["sample-peak"]), read(still["click"])
    if click == own and peak == read(still["sample-peak"]):
        return {"skip": "it changes nothing here"}
    limit = max(min(db, shown - CLICKS_STEP_DB), CLICKS_LEAST_DB)
    if max(own[1:]) >= limit:
        return {"skip": f"the program clicks by itself ({max(own[1:]):.0f} dB)"}
    worst = max(range(1, 8), key=lambda k: click[k])
    res = {"click": click[worst] if click[worst] > -math.inf else None, "limit": limit}
    if click[worst] >= limit:
        before, after = moves[worst - 1]
        count = sum(v >= limit for v in click[1:])
        res["fail"] = (f"a click of {click[worst]:.0f} dB when it goes from {before:g} to {after:g}, "
                       f"at {run['click-at'][worst]:.3f} s ({count} of 7 jumps click)")
    elif max(peak[1:]) < CLICKS_SILENT_DB:
        res["skip"] = "silent"
    elif shown - CLICKS_STEP_DB < CLICKS_LEAST_DB:
        res["skip"] = f"the sound is too rough to show a click (a step of its whole level reads {shown:.0f} dB)"
    return res


def clicks(spec, args):
    """The controls of SPEC, each jumping alone at each rate: one faustprobe run per control and
    rate, and one where nothing moves. {"test", "file", "controls", "runs": {"CONTROL@RATE":
    {"what", "click", "fail" | "skip" | "error"}}}, or with "skip" or "error"."""
    res = _result(spec)
    try:
        if args.seconds < 0.8:
            raise ValueError(f"--seconds {args.seconds:g}: the jumps would be less than 0.1 s apart")
        listed = [c for c in harness.params(args.probe, spec, args.precision) if c["kind"] != "bargraph"]
        fixed = {harness.resolve(listed, k)["path"]: float(v) for k, v in (args.hold or {}).items()}
        wanted = re.compile(args.controls or "")
    except (RuntimeError, ValueError, re.error, subprocess.TimeoutExpired) as e:
        res["error"] = str(e)
        return res
    label = lambda c: c["path"].rsplit("/", 1)[-1]
    played = any(label(c) == "gate" for c in listed)
    # the buttons held, a checkbox (a bypass, a freeze) as it is
    held = {c["path"]: c["max"] for c in listed if c["kind"] == "button" or label(c) == "gate"}
    held.update(fixed)
    ranged = [c for c in listed if c["kind"] in ("slider", "nentry") and c["path"] not in held
              and c["max"] > c["min"] and wanted.search(c["path"])]
    res["controls"] = len(ranged)
    if not ranged:
        return res
    for sr in args.rates:
        frames = int(round(sr * args.seconds))
        options = ["--in", args.input, "-n", str(frames), "--sr", str(sr), "--quiet", "--non-finite", "report",
                   "--describe", "click,click-at,sample-peak", "--describe-every", repr(args.seconds / 8),
                   *(o for path, v in held.items() for o in ("--set", f"{path}={v!r}"))]

        def render(more):
            with args.slots:
                doc, r = harness.run_json(args.probe, spec, [*options, *more], args.precision)
            if doc is None:
                raise RuntimeError(f"{harness.error_of(r)} at {sr} Hz")
            out = doc["runs"][0]
            if out["non_finite"] is not None:
                return None
            return {k: d["values"][:8] for k, d in out["describe_every"]["descriptors"].items()}

        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "out.npy")
                still = render(["--out", path])
                if still is None:
                    res["skip"] = f"not finite at {sr} Hz"
                    return res
                shown = clicks_shown(np.load(path).reshape(frames, -1)[frames // 8:])  # past the onset
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            res["error"] = str(e)
            return res

        def judge(c):
            if played and label(c) in CLICKS_NOTE:
                return {"skip": "a note writes it"}
            at, moves = clicks_schedule(c, frames)
            try:
                run = render(at)
            except (RuntimeError, subprocess.TimeoutExpired) as e:
                return {"error": str(e)}
            return {"skip": "not finite (jumps)"} if run is None else clicks_judge(run, still, shown, moves, args.db)

        with cf.ThreadPoolExecutor(args.jobs) as pool:
            for name, c, judged in zip(clicks_names(ranged), ranged, pool.map(judge, ranged)):
                res["runs"][f"{name}@{sr}"] = {"what": f"{name} jumping {c['min']:g} .. {c['max']:g}", **judged}
    return res


def clicks_summary(res):
    """One line on the controls of RES: how many were judged, and which were not and why (the
    first ones: the --json report has them all)."""
    judged = sum("skip" not in r and "error" not in r for r in res["runs"].values())
    why = {}
    for key, r in res["runs"].items():
        if "skip" in r:
            names = why.setdefault(r["skip"], [])
            if key.rsplit("@", 1)[0] not in names:
                names.append(key.rsplit("@", 1)[0])
    return (f"{judged} of {len(res['runs'])} controls judged"
            + "".join(f"; not judged, {reason}: {', '.join(names[:CLICKS_NAMED])}"
                      + (f" and {len(names) - CLICKS_NAMED} others" if len(names) > CLICKS_NAMED else "")
                      for reason, names in why.items()))


# ---------------------------------------------------------------------------
# reinit


def reinit_key(first, then):
    """The key of a pair: `192000after44100`."""
    return f"{then}after{first}"


def reinit(spec, args):
    """The pairs of REINIT_PAIRS of SPEC, faustprobe comparing each render after a second
    init() with a fresh one. {"test", "file", "runs": {KEY: {} | {"fail"} | {"skip"} |
    {"error"}}}, or with "error"; "skip": a render that is not finite, not compared, or
    silent both times."""
    res = _result(spec)
    try:
        ctrls = harness.controls(spec, args)
    except (RuntimeError, subprocess.TimeoutExpired) as e:
        res["error"] = str(e)
        return res
    for first, then in REINIT_PAIRS:
        key = reinit_key(first, then)
        frames = int(round(then * args.seconds))
        try:
            doc, r = harness.run_json(args.probe, spec, [
                "--in", excitation(args), "--block", str(args.block), "-n", str(frames), "--sr", str(then),
                "--check", f"reinit={first}", *harness.switches(ctrls, frames)], args.precision)
        except subprocess.TimeoutExpired as e:
            res["runs"][key] = {"error": str(e)}
            continue
        if doc is None:
            why = harness.error_of(r)
            if "non-finite" in why:
                # a render that is not finite is not compared: a precision check judges it
                res["runs"][key] = {"skip": why}
            else:
                res["runs"][key] = {"error": why}
            continue
        check = doc["runs"][0]["checks"][0]
        if check["agrees"]:
            why = silent(spec, args, *(c["peak"] or 0.0 for c in doc["runs"][0]["channels"]))
            res["runs"][key] = {"skip": why} if why else {}
            continue
        d = next(c for c in check["channels"] if c["first_beyond"])
        fb = d["first_beyond"]
        num = lambda v, f: "nan" if v is None else format(v, f)  # JSON null: not finite
        res["runs"][key] = {"fail": (
            f"differs from frame {fb['frame']} (channel {d['output']}): {num(fb['value'], '.9g')} fresh, "
            f"{num(fb['reference'], '.9g')} after init again; largest difference "
            f"{num(d['max_abs'], '.3g')}, {num(d['max_rel'], '.1e')} of the peak after init again")}
    return res


# ---------------------------------------------------------------------------
# long


def long_rows(spec, precision, args):
    """(rows, None) of a long render of SPEC in PRECISION, or (None, {"run": error}). A row
    per second, the outputs combined as faustlibraries' long_arch.cpp does: (second,
    largest peak, RMS of all the outputs, non-finite frames, first non-finite frame or -1,
    subnormal samples). In a second with a non-finite sample the RMS differs from
    long_arch's (faustprobe divides by the frames, long_arch by the finite samples): the
    drift is not judged then."""
    try:
        ctrls = harness.controls(spec, args)
        total = args.seconds * args.rate
        doc, r = harness.run_json(args.probe, spec, [
            "--in", excitation(args), "--block", "1024", "-n", str(total), "--sr", str(args.rate), "--quiet",
            "--segment", "1", "--non-finite", "report", *harness.switches(ctrls, total)],
            precision, timeout=args.timeout)
    except (RuntimeError, subprocess.TimeoutExpired) as e:
        return None, {"run": str(e)}
    if doc is None:
        return None, {"run": harness.error_of(r)}
    rows = []
    for s, seg in enumerate(doc["runs"][0]["segments"]):
        chans = seg["channels"]
        peak = max((c["peak"] for c in chans if c["peak"] is not None), default=0.0)
        rms = (sum((c["rms"] or 0.0) ** 2 for c in chans) / len(chans)) ** 0.5 if chans else 0.0
        firsts = [c["first_non_finite"] for c in chans if c["first_non_finite"] is not None]
        rows.append((s, peak, rms, seg["non_finite_frames"], min(firsts) if firsts else -1,
                     sum(c["subnormal"] for c in chans)))
    return rows, None


def long_analyse(rows, double_rows, args):
    """{kind: description} of the failures of one long render (ROWS, as long_rows gives
    them; DOUBLE_ROWS those of the -double render): `nonfinite`, `growth` (a peak beyond
    GROWTH times the peak of the first WARMUP seconds), `subnormal` (output samples after
    the warm-up), `drift` (a relative RMS gap beyond DRIFT that is also more than 10 times
    the gap of the EARLY seconds after the warm-up, the seconds below FLOOR left out)."""
    found = {}
    nonfinite = [(s, first) for s, _, _, n, first, _ in rows if n]
    if nonfinite:
        s, first = nonfinite[0]
        found["nonfinite"] = f"non-finite sample at frame {first} (second {s})"
    ref = max([peak for s, peak, *_ in rows if s < args.warmup] or [0.0])
    if ref > 0:
        later = [(peak, s) for s, peak, *_ in rows if s >= args.warmup]
        if later:
            peak, s = max(later)
            if peak > args.growth * ref:
                found["growth"] = (f"peak {peak:.3g} at second {s}, {peak / ref:.3g} times the"
                                   f" peak of the first {args.warmup} s ({ref:.3g})")
    sub = [(s, k) for s, _, _, _, _, k in rows if s >= args.warmup and k]
    if sub:
        found["subnormal"] = (f"{sum(k for _, k in sub)} subnormal output samples after"
                              f" {args.warmup} s, the first in second {sub[0][0]}")
    if "nonfinite" not in found:
        # the relative RMS gap of each second above the floor, after the warm-up: a drift is a
        # gap beyond DRIFT that also grew, beyond 10 times the gap of the first seconds after
        # the warm-up; a constant float/double offset is a precision check's
        d = {s: rms for s, _, rms, *_ in double_rows}
        gaps = []
        for s, _, rms, *_ in rows:
            ref = max(rms, d.get(s, 0.0))
            if s >= args.warmup and s in d and ref > args.floor:
                gaps.append((s, abs(rms - d[s]) / ref, rms, d[s]))
        early = max([g for s, g, *_ in gaps if s < args.warmup + args.early] or [0.0])
        for s, g, rms, drms in gaps:
            if s >= args.warmup + args.early and g > args.drift and g > 10 * max(early, 1e-4):
                found["drift"] = (f"second {s}: RMS {rms:.6g} in single precision, {drms:.6g} in"
                                  f" double ({g:.3g} relative, {early:.2g} in the first"
                                  f" {args.early} s after the warm-up)")
                break
    return found


def long_silent(spec, rows, args):
    """Why the long render ROWS of SPEC is not judged: silent from end to end; or None."""
    return silent(spec, args, 0.0, *(peak for _, peak, *_ in rows))


def long(spec, args, render=long_rows):
    """(test name, {kind: description}) of SPEC: RENDER(spec, precision, args) in -single
    and -double (default: faustprobe), then long_analyse."""
    rows, err = render(spec, "single", args)
    if err:
        return spec[1], err
    double_rows, err = render(spec, "double", args)
    if err:
        return spec[1], err
    return spec[1], long_analyse(rows, double_rows, args)


# ---------------------------------------------------------------------------
# sr

SR_RATES = (44100, 96000, 192000)
SR_SECONDS = 2.0
SR_BANDS = (125, 250, 500, 1000, 2000, 4000)  # octave centres (Hz), edges at c/sqrt(2) and c*sqrt(2)
SR_SHAPE_FLOOR_DB = -30.0
SR_SHAPE_DB = 1.0
SR_LEVEL_DB = 1.0
SR_FRAME = 0.02
SR_CHANNEL_FLOOR_DB = -40.0
SR_OUT_OF_BAND_DB = -20.0  # an output whose bands hold less of its power is not judged
SR_SILENT = 1e-7

# the multisine that replaces no.noise and no.multinoise: NOISE_TONES sines a semitone
# apart from 20 Hz (19.3 kHz, under Nyquist at 44.1 kHz), NOISE_CHANNELS patterns
NOISE_TONES = 120
NOISE_CHANNELS = 33  # the patterns _sr_noise(0) .. _sr_noise(32): noise, then multinoise(N <= 32)
NOISE_SEED = 20261029
NOISE_ENV = """    noise = random / RANDMAX
    with {
        random = +(seed) ~ *(1103515245); // "linear congruential"
    };    
"""
MULTINOISE = "    multinoise(N) = multirandom(N) : par(i, N, /(RANDMAX)) : par(i, N, float);\n"


def noise_tones():
    """(frequencies, amplitudes, [phases of each pattern]) of the multisine: a white
    density, the RMS level of no.noise (1/sqrt(3)), each pattern its own phases;
    NOISE_CHANNELS patterns for the noises, one more for the inputs (noise_input)."""
    f = 20.0 * 2 ** (np.arange(NOISE_TONES) / 12)
    a = np.sqrt(f) * math.sqrt(2 / (3 * f.sum()))   # sum of a^2/2 = 1/3
    rng = np.random.default_rng(NOISE_SEED)
    return f, a, [rng.uniform(0, 2 * np.pi, NOISE_TONES) for _ in range(NOISE_CHANNELS + 1)]


def noise_code():
    """Faust definitions of _sr_noise(k), the multisine of pattern k."""
    f, a, phases = noise_tones()
    lines = ["// faustcheck sr: a noise that is the same signal at every rate",
             "_sr_t = ba.time / ma.SR;"]
    for k, ph in enumerate(phases[:NOISE_CHANNELS]):
        terms = " + ".join(f"{ai:.9g}*sin({2 * np.pi * fi:.12g}*_sr_t + {pi:.9g})"
                           for fi, ai, pi in zip(f, a, ph))
        lines.append(f"_sr_noise({k}) = {terms};")
    return "\n".join(lines) + "\n"


def noise_lib(text):
    """noises.lib's TEXT with noise and multinoise replaced by the multisines; raises
    ValueError when it no longer defines them as NOISE_ENV and MULTINOISE expect."""
    for old in (NOISE_ENV, MULTINOISE):
        if text.count(old) != 1:
            raise ValueError("noises.lib no longer defines noise or multinoise as faustcheck's sr suite "
                             "expects (faustcheck.suites.NOISE_ENV, MULTINOISE)")
    text = text.replace(NOISE_ENV, "    noise = _sr_noise(0);\n")
    text = text.replace(MULTINOISE, "    multinoise(N) = par(i, N, _sr_noise(i + 1));\n")
    return text + "\n" + noise_code()


def noise_dir(source, directory):
    """Write into DIRECTORY the noises.lib of SOURCE (a path) with the multisines, and
    return DIRECTORY: given as the last -I, faustprobe reads it before the others."""
    with open(source) as f:
        text = noise_lib(f.read())
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "noises.lib"), "w") as f:
        f.write(text)
    return directory


def noise_source(faust):
    """The noises.lib a program of the project imports: that of the last -I directory that
    has one (faustprobe reads the last first), else that of `FAUST -dspdir`."""
    for d in reversed(project.get().includes):
        if os.path.isfile(os.path.join(d, "noises.lib")):
            return os.path.join(d, "noises.lib")
    r = subprocess.run([faust, "-dspdir"], capture_output=True, text=True, timeout=60)
    path = os.path.join(r.stdout.strip(), "noises.lib")
    if r.returncode != 0 or not os.path.isfile(path):
        raise RuntimeError(f"no noises.lib in the -I directories nor in `{faust} -dspdir`")
    return path


def noise_check(probe, directory):
    """None when faustprobe, given DIRECTORY as the last -I, renders no.noise as the
    multisine of pattern 0; else why not."""
    sr, frames = 48000, 64
    f, a, phases = noise_tones()
    n = np.arange(frames)[:, None] / sr
    want = (a * np.sin(2 * np.pi * f * n + phases[0])).sum(axis=1)
    with tempfile.TemporaryDirectory() as tmp:
        dsp, out = os.path.join(tmp, "noise.dsp"), os.path.join(tmp, "noise.npy")
        with open(dsp, "w") as fd:
            fd.write('import("stdfaust.lib");\nprocess = no.noise;\n')
        r = harness.run(probe, (dsp, "process"), [
            "-I", directory, "--in", "zero", "-n", str(frames), "--sr", str(sr), "--quiet", "--out", out],
            "double", timeout=600)
        if r.returncode != 0 or not os.path.exists(out):
            return harness.error_of(r)
        got = np.load(out)[:, 0]
    gap = float(np.abs(got - want).max())
    return None if gap < 1e-6 else f"no.noise is not the multisine ({gap:.3g} apart)"


def noise_input(rate, frames, path):
    """Write to PATH (raw float64, faustprobe's .f64) FRAMES of the input pattern of the
    multisine at RATE: the same signal at every rate, at the level of no.noise."""
    f, a, phases = noise_tones()
    t = np.arange(frames) / rate
    y = np.zeros(frames)
    for fi, ai, pi in zip(f, a, phases[NOISE_CHANNELS]):
        y += ai * np.sin(2 * np.pi * fi * t + pi)
    y.astype("<f8").tofile(path)


def _sum_db(levels, axis=None):
    """10 log10 of the sum of the powers given in dB, without overflow (an output of ma.MAX)."""
    top = np.max(levels, axis=axis, keepdims=True)
    return np.squeeze(top + 10 * np.log10(np.sum(10 ** ((levels - top) / 10), axis=axis, keepdims=True)))


def sr_bands(y, sr):
    """Power (dB) of Y in each octave band of SR_BANDS, and its total power (dB), from a
    periodogram without window: a window would hide the start of the render, where an
    impulse response lies, and the leakage of the rectangular one is the same function of
    time at every rate. (None, None) for a constant."""
    peak = float(np.abs(y).max()) or 1.0
    x = y / peak  # ma.MAX_test outputs 1.8e308: its mean would overflow
    x = x - x.mean()
    p = np.abs(np.fft.rfft(x)) ** 2 / len(y) ** 2
    hz = np.fft.rfftfreq(len(y), 1 / sr)
    out = []
    for c in SR_BANDS:
        sel = (hz >= c / math.sqrt(2)) & (hz < c * math.sqrt(2))
        out.append(10 * math.log10(p[sel].sum() + 1e-300))
    power = np.mean(x ** 2)
    if power < 1e-20:
        return None, None  # constant: nothing in the bands (ma.SR_test)
    gain = 20 * math.log10(peak)
    return np.array(out) + gain, 10 * math.log10(power) + gain


def sr_envelope(y, sr):
    """(onset, last time above -20 dB, last time above -40 dB) of the envelope of Y (RMS
    in SR_FRAME), in seconds; a 'last time' is None when the envelope ends above it."""
    n = max(1, int(round(SR_FRAME * sr)))
    frames = len(y) // n
    peak = np.abs(y).max()
    env = 10 * np.log10(np.mean((y[:frames * n] / peak).reshape(frames, n) ** 2, axis=1) + 1e-300)
    env -= env.max()
    onset = float(np.argmax(env > -20) * SR_FRAME)
    last = []
    for th in (-20, -40):
        above = np.flatnonzero(env > th)
        last.append(None if above[-1] >= frames - 1 else float((above[-1] + 1) * SR_FRAME))
    return onset, last[0], last[1]


def sr_describe(out, sr):
    """Per output of OUT (frames x outputs): its band levels and envelope times, or None
    for an output too quiet to judge (SR_CHANNEL_FLOOR_DB under the loudest) or lying
    outside the bands (SR_OUT_OF_BAND_DB)."""
    scale = np.maximum(np.abs(out).max(axis=0), 1e-300)
    rms = scale * np.sqrt(np.mean((out / scale) ** 2, axis=0))
    loud = rms.max()
    res = []
    for ch in range(out.shape[1]):
        if rms[ch] < SR_SILENT or 20 * math.log10(rms[ch] / loud) < SR_CHANNEL_FLOOR_DB:
            res.append(None)
            continue
        y = out[:, ch]
        bands, total = sr_bands(y, sr)
        if bands is None or _sum_db(bands) < total + SR_OUT_OF_BAND_DB:
            res.append(None)  # the output lies above or below the bands: tosc(12000), a DC
            continue
        res.append({"bands": bands.round(3).tolist(), "times": sr_envelope(y, sr)})
    return res


def sr_compare(desc):
    """The deviations of one program, {key: message}: DESC maps each rate to sr_describe,
    the first rate the reference. `spectrum`: an octave band moves by more than
    SR_SHAPE_DB against the sum of the bands; `level`: the power of the bands follows
    none of three laws within SR_LEVEL_DB, unchanged, -10 log10(SR / SR0) (white noise of
    fixed variance per sample) or -20 log10(SR / SR0) (impulses of one sample); `onset`,
    `decay`: the envelope reaches -20 dB, or stays below -20 and -40 dB, at times more
    than max(2 SR_FRAME, 10 %) apart."""
    found = {}
    rates = list(desc)
    for ch in range(len(desc[rates[0]])):
        per = [desc[r][ch] for r in rates]
        if any(d is None for d in per):
            continue
        tag = f" (output {ch})" if len(desc[rates[0]]) > 1 else ""
        b = np.array([d["bands"] for d in per])               # rates x bands
        total = _sum_db(b, axis=1)
        shape = b - total[:, None]
        judged = np.all(shape > SR_SHAPE_FLOOR_DB, axis=0)  # against the sum of the bands
        if judged.any():
            spread = shape[:, judged].max(axis=0) - shape[:, judged].min(axis=0)
            k = int(np.argmax(spread))
            if spread[k] > SR_SHAPE_DB and "spectrum" not in found:
                band = [c for c, j in zip(SR_BANDS, judged) if j][k]
                vals = shape[:, judged][:, k]
                found["spectrum"] = (f"the {band} Hz octave moves by {spread[k]:.2f} dB against the others"
                                     f"{tag}: " + " ".join(f"{v:+.2f}" for v in vals) + " dB at "
                                     + ", ".join(f"{r / 1000:g}" for r in rates) + " kHz")
            delta = total - total[0]
            law = -10 * np.log10(np.array(rates) / rates[0])
            if (min(np.abs(delta - m * law).max() for m in (0, 1, 2)) > SR_LEVEL_DB
                    and "level" not in found):
                found["level"] = (f"the level from 88 Hz to 5.7 kHz moves by "
                                  + " ".join(f"{d:+.2f}" for d in delta) + f" dB{tag}, neither unchanged nor "
                                  + " ".join(f"{d:+.2f}" for d in law) + " (white noise) nor "
                                  + " ".join(f"{2 * d:+.2f}" for d in law) + " (impulses)")
        times = [d["times"] for d in per]
        for i, (key, what) in enumerate((("onset", "reaches -20 dB"), ("decay", "stays below -20 dB"),
                                         ("decay", "stays below -40 dB"))):
            vals = [t[i] for t in times]
            if any(v is None for v in vals) or key in found:
                continue
            tol = max(2 * SR_FRAME, 0.1 * max(vals))
            if max(vals) - min(vals) > tol:
                found[key] = (f"the envelope {what} at " + ", ".join(f"{v:.2f}" for v in vals)
                              + f" s{tag} at " + ", ".join(f"{r / 1000:g}" for r in rates) + " kHz")
    return found


def sr_judge(res, render, rates, failure="skip"):
    """Fill RES with the descriptions and deviations of the renders RENDER(rate) gives
    (frames x outputs), or with "skip": a render that is not finite or silent, and one
    that fails, unless FAILURE is "error" (RES["error"] then)."""
    desc = {}
    for rate in rates:
        try:
            out = render(rate)
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            res[failure] = str(e)
            return res
        if out.shape[1] == 0 or not np.isfinite(out).all():
            res["skip"] = f"no output or not finite at {rate} Hz"
            return res
        if np.abs(out).max() < SR_SILENT:
            res["skip"] = f"silent at {rate} Hz"
            return res
        desc[rate] = sr_describe(out, rate)
    res["found"] = sr_compare(desc)
    res["desc"] = desc
    return res


def sr(spec, args):
    """SPEC rendered in -double at each rate of ARGS.rates for ARGS.seconds, compared by
    sr_compare. no.noise and no.multinoise are the multisines when ARGS.noise_dir is given
    (noise_dir); the inputs are the input pattern of the multisine when ARGS.input is
    "noise" (noise_input), else zero. {"test", "file", "found": {key: message}, "desc"},
    or with "skip" (not finite, silent) or "error" (not listed, not rendered)."""
    dsp, name = spec
    res = {"test": name, "file": project.get().rel(dsp)}
    extra = ["-I", args.noise_dir] if getattr(args, "noise_dir", None) else []
    try:
        ctrls = harness.controls(spec, args)
    except (RuntimeError, subprocess.TimeoutExpired) as e:
        res["error"] = str(e)
        return res

    def render(rate):
        frames = int(round(rate * args.seconds))
        with tempfile.TemporaryDirectory() as tmp:
            out, source = os.path.join(tmp, "out.npy"), "zero"
            if getattr(args, "input", "zero") == "noise":
                source = os.path.join(tmp, "in.f64")
                noise_input(rate, frames, source)
                source = "file:" + source
            r = harness.run(args.probe, spec, [
                *extra, "--in", source, "--block", "512", "-n", str(frames), "--sr", str(rate), "--quiet",
                "--non-finite", "report", *harness.switches(ctrls, frames), "--out", out], "double")
            # with --non-finite report, a render that is not finite is written, exit status 1
            if not os.path.exists(out):
                raise RuntimeError(f"{harness.error_of(r)} at {rate} Hz")
            data = np.load(out)
        return data.reshape(frames, -1)

    return sr_judge(res, render, args.rates, failure="error")


# ---------------------------------------------------------------------------
# precision: faustlibraries' check_precision.py, its measure and its verdict

PRECISION_RATES = (44100, 48000, 88200, 96000, 176400, 192000)
PRECISION_SECONDS = 1.0
PRECISION_THRESHOLD = 1e-3


def precision_measure(s, d, sr):
    """The single render S against the double render D at SR (frames x outputs): finite,
    peak, gap (max |s - d| / peak), level (the largest relative RMS gap of an output, a
    channel 120 dB under the loudest measured against the loudest), the diagnostics of
    error_profile and onset_bits."""
    finite_s = bool(np.isfinite(s).all())
    finite_d = bool(np.isfinite(d).all())
    m = {"finite_single": finite_s, "finite_double": finite_d}
    if not (finite_s and finite_d) or d.shape[1] == 0:
        m.update(peak=None, gap=None, level=None)
        return m
    peak = float(np.abs(d).max())
    diff = float(np.abs(s - d).max())
    m["peak"] = peak
    m["gap"] = diff / peak if peak > 1e-12 else (0.0 if diff <= 1e-12 else float("inf"))
    # Scaled by each channel's larger peak of the two builds, so that neither a
    # large signal nor a residue over a silent channel overflows.
    scale = np.maximum(np.maximum(np.abs(d).max(axis=0), np.abs(s).max(axis=0)), 1e-300)
    rms_s = scale * np.sqrt(((s / scale) ** 2).mean(axis=0))
    rms_d = scale * np.sqrt(((d / scale) ** 2).mean(axis=0))
    # A channel more than 120 dB below the loudest one is judged at the scale
    # of the loudest: relative to itself, a rounding residue reads as a huge or
    # infinite gap (ifft_test's imaginary parts are 1e-18 in double and 3e-10
    # in single, beside real parts at 0.7). Only when every channel is silent
    # in double does a residue count as an infinite gap.
    loudest = float(rms_d.max())
    level = 0.0
    for a, b in zip(rms_s, rms_d):
        ref = b if b >= 1e-6 * loudest else loudest
        if ref > 1e-12:
            level = max(level, abs(a - b) / ref)
        elif a > 1e-12:
            level = float("inf")
    m["level"] = float(level)
    # The profile squares the samples: for outputs near the largest finite
    # number (MAX_test is ma.MAX, 1.8e308 in double) that overflows. Its figures
    # are diagnostics only, the verdict rests on the scaled level above.
    with np.errstate(over="ignore", invalid="ignore"):
        m.update(error_profile(s, d, sr))
    # onset_bits[k] : the first sample where |s - d| reaches 2^-k (any channel), None if
    # never -- the precision in bits along time : k bits hold until onset_bits[k]
    ea = np.maximum.accumulate(np.abs(s - d).max(axis=1)) if d.shape[0] else np.zeros(0)
    m["onset_bits"] = [None if (i := int(np.searchsorted(ea, 2.0 ** -k, side="left"))) >= ea.size else i
                       for k in range(16)]
    return m


def error_profile(s, d, sr, env_window=0.010, trend_window=0.050, floor=1e-6, abs_floor=2.0 ** -15):
    """The error relative to the local level of the double render, and its trend.

    A pointwise relative error (s - d) / d explodes at every zero crossing of d ;
    the error is divided instead by the RMS of d over env_window around each
    sample, floored at floor x the channel's peak and at abs_floor, the step of a
    16-bit sample : where d is quieter than a 16-bit step (a silence, a decaying
    tail), the error is counted in 16-bit steps rather than relative to a level no
    16-bit output could represent. Meaningful only when the single and double
    renders are in phase (an input without phase drift).

    - rel_max    : the largest relative error, any channel, any sample ;
    - onset_1e-4, onset_1e-3 : the first time (seconds) it exceeds the threshold ;
    - growth_exp : p such that the error grows like t^p, fitted on the relative
                   RMS error of trend_window windows (the first one skipped) ;
    - error_class: exact (no error) ; flat (p < 0.25 : a rounding that does not
                   accumulate, or a fixed gain error) ; random-walk (0.25 <= p < 0.75 :
                   unbiased roundings accumulated by a recurrence, which grow like
                   sqrt(t)) ; linear (0.75 <= p < 1.5 : a bias, a frequency or a rate
                   off, whose phase or amplitude error grows like t) ; fast (p >= 1.5 :
                   an instability, a chaotic system) ; saturated (the windowed error
                   reaches 0.1 : diverged).
    """
    n, ch = d.shape
    err = np.abs(s - d)
    peak = np.abs(d).max(axis=0)
    rel = np.zeros(n)
    w = max(1, int(round(env_window * sr)))
    c2 = np.concatenate([np.zeros((1, ch)), np.cumsum(d * d, axis=0)])
    lo = np.clip(np.arange(n) - w // 2, 0, n)
    hi = np.clip(np.arange(n) + w - w // 2, 0, n)
    env = np.sqrt((c2[hi] - c2[lo]) / np.maximum(hi - lo, 1)[:, None])
    for c in range(ch):
        if peak[c] <= 1e-12:
            continue
        rel = np.maximum(rel, err[:, c] / np.maximum(env[:, c], max(floor * peak[c], abs_floor)))
    out = {"rel_max": float(rel.max()) if n else 0.0}
    for thr in (1e-4, 1e-3):
        idx = np.flatnonzero(rel > thr)
        out[f"onset_{thr:g}"] = float(idx[0] / sr) if idx.size else None
    tw = max(1, int(round(trend_window * sr)))
    k = n // tw
    if k < 3:
        out.update(growth_exp=None, error_class=None)
        return out
    e2 = (err[: k * tw] ** 2).reshape(k, tw, ch).sum(axis=1)
    d2 = (d[: k * tw] ** 2).reshape(k, tw, ch).sum(axis=1)
    d2 = np.maximum(d2, np.maximum(floor * peak, abs_floor) ** 2 * tw)
    ew = np.where(peak > 1e-12, np.sqrt(e2 / d2), 0.0).max(axis=1)
    if not ew.any():
        out.update(growth_exp=0.0, error_class="exact")
        return out
    t = (np.arange(k) + 0.5) * tw / sr
    y = np.log(np.maximum(ew[1:], 1e-15))
    x = np.log(t[1:])
    p = float(np.polyfit(x, y, 1)[0])
    out["growth_exp"] = p
    out["error_class"] = ("saturated" if ew.max() >= 0.1 else "flat" if p < 0.25 else
                          "random-walk" if p < 0.75 else "linear" if p < 1.5 else "fast")
    return out


def precision_rates(res, render, rates):
    """Fill RES["rates"] with the measure of the renders RENDER(rate) gives, (single,
    double), frames x outputs each, at each rate; a render that fails is that rate's
    "error". The growth is the peak against that of the first rate measured."""
    base_peak = None
    for sr in rates:
        try:
            s, d = render(sr)
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            res["rates"][sr] = {"error": str(e)}
            continue
        m = precision_measure(s, d, sr)
        if m["peak"] is not None:
            if base_peak is None:
                base_peak = m["peak"]
            m["growth"] = m["peak"] / base_peak if base_peak > 1e-12 else None
        res["rates"][sr] = m
    return res


def precision(spec, args):
    """SPEC rendered by faustprobe in -single and -double at each rate of ARGS.rates for
    ARGS.seconds, the inputs zero or, when ARGS.input is "noise", the input multisine of
    `sr` (noise_input), and measured (precision_measure). {"test", "file", "config",
    "rates": {rate: measure | {"error"}}}, or with "error" when its controls cannot be
    listed; precision_verdict judges it against a baseline (precision_baseline)."""
    dsp, name = spec
    res = {"test": name, "file": project.get().rel(dsp), "config": getattr(args, "config", "faustprobe"),
           "rates": {}}
    try:
        ctrls = harness.controls(spec, args)
    except (RuntimeError, subprocess.TimeoutExpired) as e:
        res["error"] = str(e)
        return res

    def render(rate):
        frames = int(round(rate * args.seconds))
        out = []
        with tempfile.TemporaryDirectory() as tmp:
            source = "zero"
            if getattr(args, "input", "zero") == "noise":
                source = os.path.join(tmp, "in.f64")
                noise_input(rate, frames, source)
                source = "file:" + source
            for prec in ("single", "double"):
                path = os.path.join(tmp, f"{prec}.npy")
                r = harness.run(args.probe, spec, [
                    "--in", source, "--block", "512", "-n", str(frames), "--sr", str(rate), "--quiet",
                    "--non-finite", "report", *harness.switches(ctrls, frames), "--out", path], prec)
                # with --non-finite report, a render that is not finite is written, exit status 1
                if not os.path.exists(path):
                    raise RuntimeError(f"{prec}: {harness.error_of(r)} at {rate} Hz")
                out.append(np.load(path).astype(np.float64).reshape(frames, -1))
        return out[0], out[1]

    return precision_rates(res, render, args.rates)


def precision_worst(res, key):
    """The largest KEY of the rates of RES, or None."""
    vals = [m.get(key) for m in res["rates"].values() if m.get(key) is not None]
    return max(vals) if vals else None


def precision_verdict(res, args, baseline):
    """Return (verdict, reason); a verdict other than ok or expected fails."""
    name = res["test"]
    if name in baseline.get("expected", {}):
        return "expected", baseline["expected"][name]
    if "error" in res:
        return "build-error", res["error"]
    rates = res["rates"]
    errors = [sr for sr, m in rates.items() if "error" in m]
    if errors:
        return "run-error", rates[errors[0]]["error"]
    bad = [str(sr) for sr, m in rates.items() if not m["finite_double"]]
    if bad:
        return "nonfinite-double", "at " + ", ".join(bad) + " Hz"
    bad = [str(sr) for sr, m in rates.items() if not m["finite_single"]]
    allowed = set(map(str, baseline.get("nonfinite", {}).get(name, [])))
    if set(bad) - allowed:
        return "nonfinite-single", "at " + ", ".join(sorted(set(bad) - allowed, key=int)) + " Hz"
    level = precision_worst(res, "level")
    if level is not None and level > args.threshold:
        limit = baseline.get("level", {}).get(name)
        if limit is None:
            return "level", f"level gap {level:.1e} > {args.threshold:g}"
        if level > limit * baseline.get("margin", 2.0):
            return "level", f"level gap {level:.1e} > baseline {limit:.1e} x {baseline.get('margin', 2.0):g}"
    return "ok", ""


def precision_stale(res, baseline):
    """Baseline entries of this test that it no longer needs."""
    name, stale = res["test"], []
    if "error" in res or any("error" in m for m in res["rates"].values()):
        return stale
    allowed = set(map(str, baseline.get("nonfinite", {}).get(name, [])))
    bad = {str(sr) for sr, m in res["rates"].items() if not m["finite_single"]}
    if allowed - bad:
        stale.append("nonfinite at " + ", ".join(sorted(allowed - bad, key=int)))
    # A level entry is reported only once the gap is below the threshold by the
    # same margin that the baseline allows above its entries: a gap just under
    # the threshold on this platform may still be just over it on another one.
    limit = baseline.get("level", {}).get(name)
    level = precision_worst(res, "level")
    below = baseline.get("threshold", 1e-3) / baseline.get("margin", 2.0)
    if limit is not None and level is not None and level <= below:
        stale.append(f"level (now {level:.1e}, below {below:g})")
    return stale


def precision_baseline(results, old, args, comment):
    """The accepted debt, as measured now, under COMMENT; `expected` is kept from the old
    file. Its format: `threshold`, `margin`, `rates`, `seconds`; `expected`, {test:
    reason}, the tests whose single and double outputs differ by definition, not judged;
    `nonfinite`, {test: [rates]}, where the single render may be non-finite; `level`,
    {test: gap}, the worst level gap accepted (times `margin`)."""
    nonfinite, level = {}, {}
    for r in results:
        if r["test"] in old.get("expected", {}) or "error" in r:
            continue
        bad = [sr for sr, m in r["rates"].items() if not m.get("finite_single", True)]
        if bad:
            nonfinite[r["test"]] = sorted(int(sr) for sr in bad)
        lv = precision_worst(r, "level")
        # An infinite gap (a residue where every channel of the double build is
        # silent) is never recorded: `inf x margin` would accept any gap, and
        # stop checking the test at all.
        if lv is not None and args.threshold < lv < float("inf"):
            level[r["test"]] = float(f"{lv:.2e}")
    return {
        "comment": comment,
        "threshold": args.threshold,
        "margin": old.get("margin", 2.0),
        "rates": args.rates,
        "seconds": args.seconds,
        "expected": old.get("expected", {}),
        "nonfinite": dict(sorted(nonfinite.items())),
        "level": dict(sorted(level.items())),
    }


# ---------------------------------------------------------------------------
# pitch

PITCH_KEYS = (28, 96)        # the default notes: MIDI keys, within the range of the control
PITCH_HOP = 0.005            # seconds between two measures of the pitch
PITCH_HOLD = 0.025           # the pitch is reached when it is held that long
PITCH_START_PERIODS = 5      # and reached within so many periods, for the lowest notes
PITCH_FLOOR_DB = -40.0       # under the loudest moment of the note: silence
PITCH_NOTE_FLOOR_DB = -60.0  # a note that much under the loudest one is silent
PITCH_REST_DB = -12.0        # what sounds before a note masks it above that level against it
PITCH_JUDGED = 0.05          # seconds: a note or a held part judged for less is not judged
PITCH_NOT_JUDGED = {         # what is not judged, as pitch_summary says it
    "silent": "silent",
    "masked": "under another note (a longer gap lets the one before end)",
    "unasked": f"with no pitch asked between {metrics.PITCH_RANGE[0]:g} and {metrics.PITCH_RANGE[1]:g} Hz",
    "short": "in notes too short for their pitch"}


def key_hz(key):
    """The frequency of a MIDI key (69: 440 Hz)."""
    return 440.0 * 2 ** ((key - 69) / 12)


def pitch_unit(path, unit=None):
    """`midi` or `hz`, the unit of a control or bargraph: UNIT when given, else that of its
    label by the names of Faust's polyphony (`key`: MIDI; `freq` and any other: Hz)."""
    return unit or ("midi" if path.rsplit("/", 1)[-1].lower() in ("key", "note", "midi") else "hz")


def pitch_notes(text):
    """The notes of TEXT, "55,62,69~71": phrases separated by commas, each a list of MIDI keys
    slurred by `~`."""
    return [[float(k) for k in phrase.split("~")] for phrase in str(text).split(",")]


def pitch_default_notes(control, unit):
    """Five notes across the range of the note CONTROL (a dict of harness.params) and
    PITCH_KEYS, the third slurred to the one a tone above."""
    lo, hi = control["min"], control["max"]
    if unit == "hz":
        lo, hi = (69 + 12 * math.log2(max(v, 1.0) / 440) for v in (lo, hi))
    lo, hi = math.ceil(lo - 1e-6), math.floor(hi + 1e-6)
    if max(lo, PITCH_KEYS[0]) <= min(hi, PITCH_KEYS[1]):
        lo, hi = max(lo, PITCH_KEYS[0]), min(hi, PITCH_KEYS[1])
    notes = [[float(round(lo + (hi - lo) * i / 4))] for i in range(5)]
    middle = notes[2][0]
    if hi - lo >= 4:
        notes[2].append(middle + 2)
    return [n for i, n in enumerate(notes) if n not in notes[:i]]


def pitch_score(notes, control, unit, gate, gestures, seconds, gap, sr):
    """How the NOTES (pitch_notes) are played at SR: (the --at options, the parts, the frames
    of the render). CONTROL takes the note in its UNIT, GATE is pressed for each phrase, after
    GAP seconds of rest (None: the notes follow each other). GESTURES, [(seconds, control,
    value)], are written during every note, and the controls they move return to `home`, their
    fourth item, when the next one starts. A part starts with a note, or with a button that a
    gesture presses, and ends where the next one or the rest does: dicts with label, key,
    first and last (frames), phrase (its index), rested (whether a rest comes before it)."""
    writes, parts, t = [], [], 0.0
    at = lambda when, path, value: writes.append((int(round(when * sr)), path, value))
    if gate is None:
        notes = [[key for phrase in notes for key in phrase]]
    for p, phrase in enumerate(notes):
        t += gap if gate else 0.0
        for i, key in enumerate(phrase):
            at(t, control["path"], key if unit == "midi" else key_hz(key))
            for path, home in {c["path"]: home for _, c, _, home in gestures}.items():
                at(t, path, home)
            if gate and i == 0:
                at(t, gate["path"], 1.0)
            name = f"{phrase[i - 1]:g}~{key:g}" if i else f"{key:g}"
            starts = [(0.0, name)]
            for when, c, value, _ in gestures:
                at(t + when, c["path"], value)
                if value > 0 and c["kind"] in ("button", "checkbox"):
                    starts.append((when, f"{key:g}+{c['path'].rsplit('/', 1)[-1]}"))
            starts.sort(key=lambda s: s[0])
            for (when, label), (end, _) in zip(starts, starts[1:] + [(seconds, "")]):
                same = sum(1 for q in parts if q["label"].split("#")[0] == label)
                parts.append({"label": label + (f"#{same + 1}" if same else ""), "key": key, "phrase": p, "rested": bool(gate),
                              "first": int(round((t + when) * sr)), "last": int(round((t + end) * sr))})
            t += seconds
        if gate:
            at(t, gate["path"], 0.0)
    options = []
    for frame, path, value in sorted(writes, key=lambda w: w[0]):
        options += ["--at", str(frame), f"{path}={value!r}"]
    return options, parts, int(round((t + (gap if gate else 0.0)) * sr))


def pitch_judge(track, masked, unasked, lowest, loudest, args):
    """The measures of one part: TRACK is metrics.pitch_near of it, MASKED and UNASKED say at
    which of its times something else sounds and nothing is asked, LOWEST is the lowest
    frequency asked, LOUDEST the level of the loudest part (dB). `judged`, and what is not,
    `silent`, `masked`, `unasked`, `short` (seconds); when enough is judged,
    `start` (seconds from the first sound to the pitch asked, None when it is never held),
    `limit` (that accepted), `held` (the seconds judged after the start), `off` and `unclear`
    (their shares beyond ARGS.cents, and without a clear pitch), `cents` (the median), `worst`
    (cents) and `worst_at` (seconds in the part), `longest` (the longest stretch off the
    pitch, seconds)."""
    times, cents, difference, level = track
    silent = level < max(level.max() + PITCH_FLOOR_DB, loudest + PITCH_NOTE_FLOOR_DB, 20 * math.log10(SR_SILENT))
    masked = masked & ~silent
    unasked = unasked & ~silent & ~masked
    judged = ~(silent | masked | unasked)
    span = lambda sel: round(float(sel.sum() * PITCH_HOP), 4)
    m = {"judged": span(judged), "silent": span(silent), "masked": span(masked), "unasked": span(unasked),
         "short": 0.0}
    if m["judged"] < PITCH_JUDGED:
        return m
    clear = np.isfinite(cents) & (difference <= args.clarity)
    right = judged & clear & (np.abs(np.where(clear, cents, 0.0)) <= args.cents)
    hold = max(1, int(round(PITCH_HOLD / PITCH_HOP)))
    runs = np.convolve(right, np.ones(hold), "valid") >= hold if len(right) >= hold else np.zeros(0, bool)
    first = int(np.argmax(judged))
    m["limit"] = max(args.start, PITCH_START_PERIODS / lowest)
    if runs.any():
        begin = int(np.argmax(runs))
        m["start"] = round(float(times[begin] - times[first]), 4)
    else:
        begin = min(len(times), first + int(round(m["limit"] / PITCH_HOP)))
        m["start"] = None
    after = np.arange(len(times)) >= begin
    held = judged & after
    m["held"] = span(held)
    if m["held"] < PITCH_JUDGED:
        return m
    m["off"] = float((held & clear & ~right).sum() / held.sum())
    m["unclear"] = float((held & ~clear).sum() / held.sum())
    longest = here = 0
    for bad in (held & ~right):
        here = here + 1 if bad else 0
        longest = max(longest, here)
    m["longest"] = round(longest * PITCH_HOP, 4)
    if (held & clear).any():
        m["cents"] = round(float(np.median(cents[held & clear])), 2)
        worst = int(np.argmax(np.where(held & clear, np.abs(np.where(clear, cents, 0.0)), -1.0)))
        m["worst"], m["worst_at"] = round(float(cents[worst]), 2), round(float(times[worst]), 4)
    return m


def pitch_verdict(m, args):
    """{"start": message, "held": message} of what fails in the measures M of a part."""
    found = {}
    if "limit" not in m:
        return found
    if m["start"] is None:
        found["start"] = f"never on the pitch asked for {PITCH_HOLD * 1000:.0f} ms"
    elif m["start"] > m["limit"] + 1e-9:
        found["start"] = f"on the pitch asked after {m['start'] * 1000:.0f} ms (limit {m['limit'] * 1000:.0f} ms)"
    if m.get("off", 0.0) + m.get("unclear", 0.0) > args.held:
        why = (f"off the pitch asked for {100 * (m['off'] + m['unclear']):.1f} % of the held part (limit "
               f"{100 * args.held:g} %): {100 * m['off']:.1f} % beyond {args.cents:g} cents, "
               f"{100 * m['unclear']:.1f} % without a clear pitch, {m['longest'] * 1000:.0f} ms at a stretch")
        if "worst" in m:
            why += f"; {m['worst']:+.0f} cents at {m['worst_at']:.2f} s, median {m['cents']:+.0f}"
        found["held"] = why
    return found


def pitch_measure(y, sr, parts, asked, args, voices=None):
    """The measures (pitch_judge) of each of PARTS (pitch_score) of Y, one output at SR: ASKED
    is the frequency asked at each sample (0: none), VOICES how many notes the program says it
    sounds (None: it does not say)."""
    tracks = [metrics.pitch_near(y[p["first"]:p["last"]], sr, asked[p["first"]:p["last"]], PITCH_HOP)
              for p in parts]
    loudest = max((t[3].max() for t in tracks if t is not None), default=-math.inf)
    low, high = metrics.PITCH_RANGE
    rest, out = {}, []
    for p, track in zip(parts, tracks):
        if p["phrase"] not in rest:  # what still sounds just before the phrase
            before = y[max(0, p["first"] - int(PITCH_JUDGED * sr)):p["first"]]
            rest[p["phrase"]] = (10 * math.log10(max(float(np.var(before)), 1e-300))
                                 if len(before) and p["rested"] else -math.inf)
        if track is None:
            want = asked[p["first"]:p["last"]]
            why = "short" if ((want >= low) & (want <= high)).any() else "unasked"
            out.append({**dict.fromkeys(PITCH_NOT_JUDGED, 0.0), "judged": 0.0,
                        why: round((p["last"] - p["first"]) / sr, 4)})
            continue
        times, cents, difference, level = track
        index = p["first"] + np.round(times * sr).astype(int)
        masked = level + PITCH_REST_DB < rest[p["phrase"]]
        if voices is not None:
            masked = masked | (voices[index] > 1)
        want = asked[p["first"]:p["last"]]
        lowest = float(want[(want >= low) & (want <= high)].min())
        unasked = ~((asked[index] >= low) & (asked[index] <= high))
        out.append(pitch_judge(track, masked, unasked, lowest, loudest, args))
    return out


def _bargraphs(spec, args, options, paths, frames, block):
    """The bargraphs PATHS of the render of OPTIONS at each of its FRAMES (faustprobe reads
    them at the end of each BLOCK)."""
    doc = harness.run(args.probe, spec, [*options, "--block", str(block), "--every", str(block), "--bargraphs"],
                      args.precision)
    rows = [line for line in doc.stdout.splitlines() if line and not line.startswith("#")]
    if doc.returncode != 0 or not rows:
        raise RuntimeError(harness.error_of(doc))
    head, *rows = csv.reader(rows)
    return [np.repeat([float(r[head.index(path)]) for r in rows], block)[:frames] for path in paths]


def pitch(spec, args):
    """The notes of SPEC, played and followed at each rate, in each of ARGS.settings: the pitch
    of its loudest output (or ARGS.output) against the one asked, that of the note control or
    of the bargraph ARGS.asked. {"test", "file", "runs": {"start:NOTE@RATE", "held:NOTE@RATE":
    {"what", "fail"?}}, "parts": {"NOTE@RATE": measures}}, NOTE followed by ":SETTING" for the
    settings other than `default`; or with "skip" (not an instrument, silent, not finite) or
    "error". An instrument has the controls of Faust's polyphony, `freq` or `key` and `gate`;
    any other program needs ARGS.note: the `freq` of a filter asks for no pitch."""
    res = _result(spec)
    res["parts"] = {}
    try:
        listed = harness.params(args.probe, spec, args.precision)
    except (RuntimeError, subprocess.TimeoutExpired) as e:
        res["error"] = str(e)
        return res
    settable = ("slider", "nentry", "button", "checkbox")
    labels = {c["path"].rsplit("/", 1)[-1] for c in listed if c["kind"] in settable}
    try:
        if args.note:
            control = harness.resolve(listed, args.note, ("slider", "nentry"))
        else:
            named = [n for n in ("freq", "key") if n in labels]
            if not named or not (args.gate or "gate" in labels):
                res["skip"] = "not an instrument: no control freq or key, with a gate (else name it: option note)"
                return res
            control = harness.resolve(listed, named[0], ("slider", "nentry"))
        gate = None
        if args.gate or "gate" in labels:
            gate = harness.resolve(listed, args.gate or "gate", settable)
        graphs = [harness.resolve(listed, g, ("bargraph",))["path"] for g in (args.asked, args.voices) if g]
        unit = pitch_unit(control["path"], args.note_unit)
        notes = pitch_notes(args.notes) if args.notes else pitch_default_notes(control, unit)
        plans = []
        for name, setting in (args.settings or {"default": {}}).items():
            paths = {harness.resolve(listed, k, settable)["path"]: v for k, v in setting.items()}
            gestures = []
            for when, moved in args.at or []:
                for k, value in moved.items():
                    c = harness.resolve(listed, k, settable)
                    gestures.append((float(when), c, float(value), float(paths.get(c["path"], c["init"]))))
            plans.append((name, paths, gestures))
    except ValueError as e:
        res["error"] = str(e)
        return res
    silent = True
    for sr in args.rates:
        for name, paths, gestures in plans:
            at, parts, frames = pitch_score(notes, control, unit, gate, gestures, args.seconds, args.gap, sr)
            block = 64 * max(1, round(sr / 48000))
            options = ["--in", "zero", "-n", str(frames), "--sr", str(sr), "--non-finite", "report",
                       *(o for path, v in paths.items() for o in ("--set", f"{path}={v!r}")), *at]
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    out = os.path.join(tmp, "out.npy")
                    r = harness.run(args.probe, spec, [*options, "--block", str(block), "--quiet", "--out", out],
                                    args.precision)
                    if not os.path.exists(out):
                        raise RuntimeError(f"{harness.error_of(r)} at {sr} Hz")
                    data = np.load(out).astype(np.float64).reshape(frames, -1)
                if data.shape[1] == 0 or not np.isfinite(data).all():
                    res["skip"] = f"no output or not finite at {sr} Hz"
                    return res
                read = iter(_bargraphs(spec, args, options, graphs, frames, block) if graphs else [])
            except (RuntimeError, subprocess.TimeoutExpired) as e:
                res["error"] = str(e)
                return res
            asked = np.zeros(frames)
            if args.asked:
                asked = next(read)
                if pitch_unit(args.asked, args.asked_unit) == "midi":
                    asked = np.where(asked > 0, key_hz(asked), 0.0)
            else:
                for p in parts:
                    asked[p["first"]:p["last"]] = key_hz(p["key"])
            voices = next(read) if args.voices else None
            y = data[:, int(np.argmax(data.std(axis=0))) if args.output is None else args.output]
            silent = silent and float(np.std(y)) < SR_SILENT
            for p, m in zip(parts, pitch_measure(y, sr, parts, asked, args, voices)):
                note = p["label"] + ("" if name == "default" else f":{name}")
                res["parts"][f"{note}@{sr}"] = m
                failed = pitch_verdict(m, args)
                for kind, judged in (("start", "limit" in m), ("held", "off" in m)):
                    if judged:
                        run = {"what": f"{kind} of the note {note}"}
                        if kind in failed:
                            run["fail"] = failed[kind]
                        res["runs"][f"{kind}:{note}@{sr}"] = run
    if silent:
        res["skip"] = "silent"
    return res


def pitch_summary(res):
    """One line on the notes of RES: what was judged, the starts, the held parts, and what was
    not judged and why."""
    parts = list(res["parts"].values())
    total = {k: sum(m[k] for m in parts) for k in ("judged", *PITCH_NOT_JUDGED)}
    starts = [m["start"] for m in parts if m.get("start") is not None]
    held = [m["off"] + m["unclear"] for m in parts if "off" in m]
    line = f"{sum('limit' in m for m in parts)} notes judged for {total['judged']:.1f} s"
    if starts:
        line += (f"; on the pitch asked after {1000 * sum(starts) / len(starts):.0f} ms on average, "
                 f"{1000 * max(starts):.0f} at worst")
    if held:
        line += f"; held part off it {100 * sum(held) / len(held):.1f} % of the time, {100 * max(held):.1f} at worst"
    why = [f"{total[k]:.1f} s {what}" for k, what in PITCH_NOT_JUDGED.items() if total[k] >= 0.05]
    none = [key for key, m in res["parts"].items() if "limit" not in m]
    if why:
        line += "; not judged: " + ", ".join(why)
    if none:
        line += f"; notes not judged at all: {', '.join(none)}"
    return line
