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
  default render's peak, fails. ARGS: probe, precision, rates, seconds,
  growth, faust.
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
  compile).
- `reinit`: an instance initialized at R0, run, then initialized again at R
  must equal a fresh one at R, sample for sample (faustprobe --check
  reinit=R0), for the pairs of REINIT_PAIRS. ARGS: probe, precision,
  seconds, block, faust.
- `long`: minutes in -single and -double, analysed per second: a non-finite
  sample, a growth, subnormal outputs, or a single/double RMS gap that grows
  (drift). ARGS: probe, rate, seconds, warmup, growth, drift, early, floor,
  timeout, faust.

All use the schedule of faustcheck.harness (inputs at zero, buttons and
checkboxes pressed until half the run). A render that is not finite with the
default controls is not judged by `extremes` and `reinit`: it is the business
of a precision check.
"""

import os
import subprocess
import tempfile

from . import harness, project

REINIT_PAIRS = [(48000, 48000), (44100, 192000), (192000, 44100)]


def _result(spec):
    dsp, name = spec
    return {"test": name, "file": project.get().rel(dsp), "runs": {}}


# ---------------------------------------------------------------------------
# extremes


def extremes_settings(ctrls):
    """The control settings to render, with a readable name for each: CTRLS are
    (index, min, max, init, label) in the order of the user interface."""
    s = [("min", "all at min"), ("max", "all at max")]
    if len(ctrls) > 1:
        for i, lo, hi, _, label in ctrls:
            s.append((f"min:{i}", f"{label} = {lo:g}"))
            s.append((f"max:{i}", f"{label} = {hi:g}"))
    return s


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
    """The peaks of the renders held at the settings KEYS (`min`, `max:3`...) at rate SR,
    the default first, by one faustprobe --points run: [peak or None when not finite],
    or raises RuntimeError with the run's error."""
    frames = int(round(sr * args.seconds))
    with tempfile.TemporaryDirectory() as tmp:
        points = os.path.join(tmp, "settings.csv")
        with open(points, "w") as f:
            f.write(",".join(c["path"] for c in ranged) + "\n")
            f.write(",".join(repr(c["init"]) for c in ranged) + "\n")
            for key in keys:
                bound = "max" if key.startswith("max") else "min"
                only = int(key.split(":")[1]) if ":" in key else None
                f.write(",".join(repr(c[bound] if only in (None, i) else c["init"])
                                 for i, c in enumerate(ranged)) + "\n")
        doc, r = harness.run_json(args.probe, spec, [
            "--in", "zero", "--block", "512", "-n", str(frames), "--sr", str(sr),
            "--non-finite", "report", *harness.switches(listed, frames),
            "--points", points, "--reduce", "peak"], args.precision)
    if doc is None:
        raise RuntimeError(harness.error_of(r))
    return [None if out["non_finite"] is not None or not out["peak"] else max(float(v) for v in out["peak"])
            for out in doc["runs"]]


def extremes(spec, args):
    """The settings of SPEC: one faustprobe --points run per rate, its first row the
    default setting, then a row per setting. {"test", "file", "controls", "runs":
    {"KEY@RATE": {"what", "peak" | "fail"}}}, or with "error"."""
    res = _result(spec)
    try:
        listed, ranged, ctrls = _ranged(spec, args)
    except (RuntimeError, subprocess.TimeoutExpired) as e:
        res["error"] = str(e)
        return res
    res["controls"] = len(ctrls)
    if not ctrls:
        return res
    sets = extremes_settings(ctrls)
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
            if peak is None:
                run["fail"] = "not finite"
            else:
                run["peak"] = peak
                if peak > limit:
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
                    "--in", "zero", "--block", str(args.block), "-n", str(frames), "--sr", str(sr),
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
                if top > args.growth * ref:
                    at = max((c for c in chans if c["peak"] is not None), key=lambda c: c["peak"])["peak_at"]
                    run["fail"] = (f"peak {top:.3g} (segment {at * 8 // frames}) > {args.growth:g} x "
                                   f"max(1, default {default:.3g}, held bounds "
                                   f"{', '.join(f'{b:.3g}' for b in bounds)})")
            res["runs"][f"{key}@{sr}"] = run
    return res


# ---------------------------------------------------------------------------
# reinit


def reinit_key(first, then):
    """The key of a pair: `192000after44100`."""
    return f"{then}after{first}"


def reinit(spec, args):
    """The pairs of REINIT_PAIRS of SPEC, faustprobe comparing each render after a second
    init() with a fresh one. {"test", "file", "runs": {KEY: {} | {"fail"} | {"skip"} |
    {"error"}}}, or with "error"; "skip": a render that is not finite, not compared."""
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
                "--in", "zero", "--block", str(args.block), "-n", str(frames), "--sr", str(then),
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
            res["runs"][key] = {}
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
            "--in", "zero", "--block", "1024", "-n", str(total), "--sr", str(args.rate), "--quiet",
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
