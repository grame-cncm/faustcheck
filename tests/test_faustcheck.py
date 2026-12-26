"""faustcheck's tests: python -m unittest discover -s tests (from the repository root).

The unit tests need numpy only. The suites run on examples/faustcheck.json
when a faustprobe of December 2026 is found ($FAUSTPROBE_CPP, $FAUSTPROBE,
the PATH...); they are skipped otherwise, saying why.
"""

import json
import os
import subprocess
import sys
import tempfile
import types
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from faustcheck import baseline, cases, harness, metrics, project, suites  # noqa: E402

EXAMPLE = os.path.join(REPO, "examples", "faustcheck.json")


class ProjectTest(unittest.TestCase):
    def test_defaults_and_options(self):
        with tempfile.TemporaryDirectory() as root:
            p = project.configure(root)
            self.assertEqual(p.includes, [os.path.abspath(root)])
            self.assertEqual(p.include_options(), ["-I", os.path.abspath(root)])
            self.assertEqual(p.rel(os.path.join(root, "a", "b.dsp")), os.path.join("a", "b.dsp"))
            self.assertIs(project.get(), p)
            self.assertIsNone(p.arch)
            with self.assertRaises(ValueError):
                project.configure(root, faustprobe="python")


class BaselineTest(unittest.TestCase):
    def test_stale_and_merge(self):
        entries = {"a_test": {"min": "why", "max": "why"}}
        found = {"a_test": {"min": "peak 1e9"}, "b_test": {"max": "not finite"}}
        self.assertEqual(baseline.stale(entries, found), ["a_test: max"])
        merged = baseline.merge(found, entries)
        self.assertEqual(merged["a_test"], {"min": "why"})
        self.assertTrue(merged["b_test"]["max"].startswith("TODO"))

    def test_kinds(self):
        old = {"a_test": {"kinds": ["drift"], "reason": "why"}}
        results = {"a_test": {"drift": "second 60", "growth": "peak"}, "b_test": {}}
        problems, stale = baseline.judge_kinds(results, old, "long-baseline.json")
        self.assertEqual(problems, ["a_test: growth: peak"])
        self.assertEqual(stale, [])
        problems, stale = baseline.judge_kinds({"a_test": {}}, old, "long-baseline.json")
        self.assertEqual(len(stale), 1)


class CasesTest(unittest.TestCase):
    def write(self, tmp, conf):
        path = os.path.join(tmp, "faustcheck.json")
        with open(path, "w") as f:
            json.dump(conf, f)
        return path

    def test_cases_and_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            open(os.path.join(tmp, "voice.dsp"), "w").close()
            path = self.write(tmp, {"includes": ["."], "faustprobe": "rust",
                                    "cases": [{"dsp": "voice.dsp"},
                                              {"dsp": "voice.dsp", "process": "chorus"}]})
            conf, found = cases.load(path)
            self.assertEqual([c.name for c in found], ["voice", "chorus"])
            self.assertEqual(found[1][1], "chorus")
            self.assertEqual(project.get().faustprobe, "rust")
            self.assertEqual(cases.baseline_path(conf, "long"),
                             os.path.join(project.get().root, "long-baseline.json"))

    def test_names_given_twice(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write(tmp, {"cases": [{"dsp": "a/x.dsp"}, {"dsp": "b/x.dsp"}]})
            with self.assertRaises(ValueError):
                cases.load(path)

    def test_unknown_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                cases.load(self.write(tmp, {"case": []}))


class SuitesTest(unittest.TestCase):
    args = types.SimpleNamespace(warmup=2, growth=100.0, drift=1e-2, early=8, floor=1e-5)

    @staticmethod
    def rows(rms, peak=None, nonfinite=None, subnormal=None):
        return [(s, (peak or {}).get(s, 0.5), r, 1 if nonfinite == s else 0,
                 s * 48000 if nonfinite == s else -1, (subnormal or {}).get(s, 0)) for s, r in enumerate(rms)]

    def test_long_quiet(self):
        same = [0.3] * 30
        self.assertEqual(suites.long_analyse(self.rows(same), self.rows(same), self.args), {})

    def test_long_drift(self):
        double = [0.3] * 30
        single = [0.3] * 15 + [0.32] * 15
        found = suites.long_analyse(self.rows(single), self.rows(double), self.args)
        self.assertEqual(list(found), ["drift"])
        self.assertIn("second 15", found["drift"])

    def test_long_constant_gap_is_not_a_drift(self):
        double = [0.3] * 30
        single = [0.31] * 30  # the same gap from the start: a precision matter
        self.assertEqual(suites.long_analyse(self.rows(single), self.rows(double), self.args), {})

    def test_long_growth_nonfinite_subnormal(self):
        rows = self.rows([0.3] * 30, peak={20: 80.0}, nonfinite=25, subnormal={5: 12})
        found = suites.long_analyse(rows, self.rows([0.3] * 30), self.args)
        self.assertEqual(sorted(found), ["growth", "nonfinite", "subnormal"])

    def test_extremes_settings(self):
        one = [(0, 0.0, 1.0, 0.5, "gain")]
        self.assertEqual([k for k, _ in suites.extremes_settings(one)], ["min", "max"])
        two = one + [(1, 20.0, 2000.0, 440.0, "freq")]
        self.assertEqual([k for k, _ in suites.extremes_settings(two)],
                         ["min", "max", "min:0", "max:0", "min:1", "max:1"])
        self.assertEqual(suites.reinit_key(44100, 192000), "192000after44100")

    def test_extremes_random(self):
        few = suites.extremes_random(24, 10)
        self.assertEqual(len(set(few)), 10)
        self.assertTrue(all(len(s) == 24 and set(s) == {"+", "-"} for s in few))
        # the same at every run, and at the start of a longer one
        self.assertEqual(suites.extremes_random(24, 60)[:10], few)
        # every combination but all at min and all at max, when there are no more
        self.assertEqual(suites.extremes_random(2, 60), ["-+", "+-"])
        self.assertEqual(len(suites.extremes_random(5, 30)), 30)
        self.assertEqual(len(set(suites.extremes_random(5, 29))), 29)
        self.assertEqual(suites.extremes_random(1, 60), [])
        self.assertEqual(suites.extremes_random(0, 60), [])
        self.assertEqual(suites.extremes_random(5, 0), [])
        three = [(i, 0.0, 1.0, 0.5, name) for i, name in enumerate(("a", "b", "c"))]
        named = dict(suites.extremes_settings(three, 60)[8:])
        self.assertEqual(len(named), 6)
        self.assertEqual(named["bounds:+--"], "a at max, the rest at min")
        self.assertEqual(named["bounds:+-+"], "b at min, the rest at max")
        ranged = [{"path": f"/p/{n}", "init": 0.5, "min": 0.0, "max": 1.0} for n in "abc"]
        self.assertEqual([suites._setting(k, ranged) for k in ("min", "max:1", "bounds:+-+")],
                         [[0.0, 0.0, 0.0], [0.5, 1.0, 0.5], [1.0, 0.0, 1.0]])

    def test_unjudged(self):
        res = {"test": "t", "controls": 3, "runs": {
            "max@44100": {"peak": 0.5}, "min:0@44100": {"peak": 0.0, "skip": "silent"},
            "bounds:++-@44100": {"peak": 0.5}}}
        entries = {"max": "", "min:0": "", "bounds:++-": "", "bounds:+--": "", "bounds:+-": ""}
        # bounds:+- has two controls, the program now three
        self.assertEqual(suites.unjudged(entries, res), {"min:0", "bounds:+--"})

    def test_silent(self):
        spec = ("x.dsp", "process")
        old = types.SimpleNamespace()  # faustlibraries' scripts: no `input`
        self.assertEqual(suites.excitation(old), "zero")
        self.assertIsNone(suites.silent(spec, old, 0.0))
        noise = types.SimpleNamespace(input="noise")
        self.assertEqual(suites.excitation(noise), "white:1")
        self.assertEqual(suites.silent(spec, noise, 0.0, 1e-9), "silent")
        self.assertIsNone(suites.silent(spec, noise, 0.0, 0.5))  # a gain at 0: the default sounds
        self.assertEqual(suites.excitation(types.SimpleNamespace(input="sine:440")), "sine:440")
        with tempfile.TemporaryDirectory() as root:
            root = project.configure(root).root
            for given, path in (("file:in/a.wav:0", os.path.join(root, "in/a.wav:0")), ("file:/a.wav", "/a.wav")):
                self.assertEqual(suites.excitation(types.SimpleNamespace(input=given)), "file:" + path)

    def test_jumps_settings_and_schedule(self):
        one = [(0, 0.0, 1.0, 0.5, "gain")]
        self.assertEqual(suites.jumps_settings(one), [("jump", ("min", "max"), "all jumping")])
        two = one + [(1, 20.0, 2000.0, 440.0, "freq")]
        self.assertEqual([(k, h) for k, h, _ in suites.jumps_settings(two)],
                         [("jump", ("min", "max")), ("jump:0", ("min:0", "max:0")),
                          ("jump:1", ("min:1", "max:1"))])
        ranged = [{"path": "/p/gain", "init": 0.5, "min": 0.0, "max": 1.0},
                  {"path": "/p/freq", "init": 440.0, "min": 20.0, "max": 2000.0}]
        at = suites.jump_schedule(ranged, 44100, only=1)
        # the eighths of the run, default, max, min, max, min, max, min, default
        self.assertEqual([(at[i + 1], at[i + 2]) for i in range(0, len(at), 3)],
                         [("5512", "/p/freq=2000.0"), ("11025", "/p/freq=20.0"),
                          ("16537", "/p/freq=2000.0"), ("22050", "/p/freq=20.0"),
                          ("27562", "/p/freq=2000.0"), ("33075", "/p/freq=20.0"),
                          ("38587", "/p/freq=440.0")])
        self.assertEqual(len(suites.jump_schedule(ranged, 44100)), 7 * 2 * 3)
        self.assertEqual([k for k, _, _ in suites.jumps_settings(two, alone=False)], ["jump"])


class SrTest(unittest.TestCase):
    def test_noise_lib(self):
        text = "header\n" + suites.NOISE_ENV + "middle\n" + suites.MULTINOISE + "end\n"
        out = suites.noise_lib(text)
        self.assertIn("    noise = _sr_noise(0);\n", out)
        self.assertIn("multinoise(N) = par(i, N, _sr_noise(i + 1));", out)
        self.assertIn(f"_sr_noise({suites.NOISE_CHANNELS - 1}) = ", out)
        with self.assertRaises(ValueError):
            suites.noise_lib("noise = random / RANDMAX;\n")

    @staticmethod
    def desc(make):
        return {sr: suites.sr_describe(make(sr, np.arange(2 * sr) / sr)[:, None], sr)
                for sr in suites.SR_RATES}

    def test_same_signal_at_every_rate(self):
        burst = lambda sr, t: np.sin(2 * np.pi * 440 * t) * np.exp(-t / 0.2)
        self.assertEqual(suites.sr_compare(self.desc(burst)), {})

    def test_white_noise_follows_its_law(self):
        # a fixed variance per sample: the power of the bands falls by 10 log10(SR / 44100)
        noise = lambda sr, t: np.random.default_rng(1).uniform(-1, 1, len(t))
        self.assertEqual(suites.sr_compare(self.desc(noise)), {})

    def test_decay_in_samples(self):
        burst = lambda sr, t: np.sin(2 * np.pi * 440 * t) * np.exp(-np.arange(len(t)) / 8820)
        found = suites.sr_compare(self.desc(burst))
        self.assertIn("0.4", found["decay"])

    def test_comb_in_samples(self):
        # noise through a comb of 63 samples: teeth 700 Hz apart at 44.1 kHz, 3 kHz at 192 kHz
        def comb(sr, t):
            x = np.random.default_rng(1).uniform(-1, 1, len(t) // 63 * 63).reshape(-1, 63)
            for k in range(1, len(x)):
                x[k] += 0.9 * x[k - 1]
            return np.concatenate([x.ravel(), np.zeros(len(t) - x.size)])
        self.assertIn("spectrum", suites.sr_compare(self.desc(comb)))


class PrecisionTest(unittest.TestCase):
    args = types.SimpleNamespace(threshold=1e-3, rates=[44100, 192000], seconds=0.1)

    @staticmethod
    def result(single, double, rates=(44100, 192000)):
        res = {"test": "a_test", "rates": {}}
        return suites.precision_rates(res, lambda sr: (single(sr), double(sr)), rates)

    def test_measure_and_verdict(self):
        t = lambda sr: np.arange(sr // 10)[:, None] / sr
        d = lambda sr: np.sin(2 * np.pi * 440 * t(sr))
        same = self.result(d, d)
        self.assertEqual(suites.precision_verdict(same, self.args, {}), ("ok", ""))
        louder = self.result(lambda sr: 1.01 * d(sr), d)
        verdict, why = suites.precision_verdict(louder, self.args, {})
        self.assertEqual(verdict, "level")
        self.assertIn("1.0e-02", why)
        # accepted up to its entry times the margin; stale once below threshold / margin
        base = {"level": {"a_test": 0.01}, "margin": 2.0, "threshold": 1e-3}
        self.assertEqual(suites.precision_verdict(louder, self.args, base)[0], "ok")
        self.assertEqual(suites.precision_stale(same, base), ["level (now 0.0e+00, below 0.0005)"])
        nan = self.result(lambda sr: d(sr) * np.nan, d)
        self.assertEqual(suites.precision_verdict(nan, self.args, {}), ("nonfinite-single", "at 44100, 192000 Hz"))
        written = suites.precision_baseline([louder, nan], {}, self.args, "c")
        self.assertEqual(written["level"], {"a_test": 0.01})
        self.assertEqual(written["nonfinite"], {"a_test": [44100, 192000]})


class PitchTest(unittest.TestCase):
    args = types.SimpleNamespace(cents=30.0, start=0.06, held=0.02, clarity=0.2)
    SR = 44100

    def tone(self, hz, harmonics=30):
        """A sawtooth that follows HZ, one frequency per sample."""
        phase = 2 * np.pi * np.cumsum(hz) / self.SR
        top = max(1, min(harmonics, int(18000 / hz.max())))
        return sum(np.sin(k * phase) / k for k in range(1, top + 1))

    def measure(self, cents, hz=220.0, asked=None, y=None, seconds=1.5, voices=None):
        """The measures and the verdict of one note of HZ played CENTS (one per sample, or a
        number) away."""
        n = int(seconds * self.SR)
        f = np.full(n, hz)
        y = self.tone(f * metrics.ratio(cents)) if y is None else y
        part = {"label": "57", "key": 57, "phrase": 0, "rested": True, "first": 0, "last": n}
        m, = suites.pitch_measure(y, self.SR, [part], f if asked is None else asked, self.args, voices)
        return m, suites.pitch_verdict(m, self.args)

    def test_in_tune(self):
        for hz in (41.2, 220.0, 987.8, 2093.0):
            m, failed = self.measure(0.0, hz)
            self.assertEqual(failed, {}, hz)
            self.assertEqual((m["start"], m["off"], m["unclear"]), (0.0, 0.0, 0.0), hz)
            self.assertLess(abs(m["worst"]), 2.0, hz)

    def test_out_of_tune_by_a_known_interval(self):
        for hz in (41.2, 220.0, 2093.0):
            m, failed = self.measure(20.0, hz)
            self.assertEqual(failed, {})
            self.assertAlmostEqual(m["cents"], 20.0, delta=1.5)
            m, failed = self.measure(-45.0, hz)
            self.assertEqual(sorted(failed), ["held", "start"])
            self.assertIsNone(m["start"])
            self.assertAlmostEqual(m["cents"], -45.0, delta=1.5)
            self.assertEqual(m["off"], 1.0)

    def test_dive_in_a_held_note(self):
        # 94 cents down for 80 ms: the median of the note does not move
        t = np.arange(int(1.5 * self.SR)) / self.SR
        m, failed = self.measure(np.where((t > 0.8) & (t < 0.88), -94.0, 0.0))
        self.assertEqual(list(failed), ["held"])
        self.assertEqual(m["start"], 0.0)
        self.assertLess(abs(m["cents"]), 1.0)
        self.assertAlmostEqual(m["longest"], 0.08, delta=0.02)
        self.assertAlmostEqual(m["worst"], -94.0, delta=3.0)
        self.assertAlmostEqual(m["worst_at"], 0.83, delta=0.05)

    def test_late_start(self):
        t = np.arange(int(1.5 * self.SR)) / self.SR
        for late in (0.04, 0.12):
            m, failed = self.measure(np.where(t < late, -80.0, 0.0))
            self.assertAlmostEqual(m["start"], late, delta=0.012)
            self.assertEqual(list(failed), ["start"] if late > 0.06 else [])
        # five periods of a low note are longer than 60 ms
        m, failed = self.measure(np.where(t < 0.1, -80.0, 0.0), 41.2)
        self.assertAlmostEqual(m["limit"], 5 / 41.2)
        self.assertEqual(failed, {})

    def test_vibrato(self):
        t = np.arange(int(1.5 * self.SR)) / self.SR
        wave = np.sin(2 * np.pi * 5.6 * t)
        self.assertEqual(self.measure(20 * wave)[1], {})
        # wider than the tolerance: off the note asked, not off a pitch asked with its vibrato
        self.assertEqual(list(self.measure(60 * wave)[1])[-1], "held")
        self.assertEqual(self.measure(60 * wave, asked=220.0 * metrics.ratio(60 * wave))[1], {})

    def test_another_note(self):
        m, failed = self.measure(1200.0)  # repeats at the period asked too
        self.assertAlmostEqual(m["cents"], 1200.0, delta=1.0)
        self.assertEqual(sorted(failed), ["held", "start"])
        for cents in (-1200.0, 200.0):    # nothing near the pitch asked
            m, failed = self.measure(cents)
            self.assertEqual(m["unclear"], 1.0)
        noise = np.random.default_rng(1).uniform(-1, 1, int(1.5 * self.SR))
        self.assertEqual(self.measure(0.0, y=noise)[0]["unclear"], 1.0)
        tone = self.tone(np.full(len(noise), 220.0))
        self.assertEqual(self.measure(0.0, y=tone / tone.std() + 0.316 * noise / noise.std())[1], {})

    def test_not_judged(self):
        n = int(1.5 * self.SR)
        t = np.arange(n) / self.SR
        tone = self.tone(np.full(n, 220.0))
        # a decay: silent from 40 dB under its start, half a second here; an offset is no sound
        m, failed = self.measure(0.0, y=tone * 10 ** (-80 * t / 20) + 0.5)
        self.assertEqual(failed, {})
        self.assertAlmostEqual(m["judged"], 0.5, delta=0.02)
        self.assertGreater(m["silent"], 0.9)
        m, failed = self.measure(0.0, y=np.zeros(n))
        self.assertNotIn("limit", m)
        self.assertEqual((m["judged"], failed), (0.0, {}))
        # several notes for the last half second, says the program
        m, failed = self.measure(np.where(t > 1.0, 100.0, 0.0), voices=np.where(t > 0.97, 2, 1))
        self.assertEqual(failed, {})
        self.assertGreater(m["masked"], 0.4)
        # no pitch asked, then no time to hear one
        self.assertEqual(self.measure(0.0, asked=np.zeros(n))[0]["unasked"], 1.5)
        self.assertEqual(self.measure(0.0, 41.2, seconds=0.05)[0]["short"], 0.05)

    def test_the_note_before_still_sounds(self):
        n = self.SR
        before, after = self.tone(np.full(2 * n, 220.0)), self.tone(np.full(n, 330.0))
        note = {"key": 64, "phrase": 1, "rested": True, "label": "64", "first": n, "last": 2 * n}
        for level, masked in ((0.0, False), (0.02, False), (0.5, True)):
            y = before.copy()
            y[n // 2:] *= level
            y[n:] += after
            m, = suites.pitch_measure(y, self.SR, [note], np.full(2 * n, 330.0), self.args)
            self.assertEqual(m["judged"] == 0, masked, level)
            self.assertEqual(suites.pitch_verdict(m, self.args), {}, level)

    def test_score(self):
        self.assertEqual(suites.pitch_notes("55,69~71.5"), [[55.0], [69.0, 71.5]])
        self.assertEqual(suites.pitch_unit("/v/key"), "midi")
        self.assertEqual(suites.pitch_unit("/v/freq"), "hz")
        self.assertEqual(suites.pitch_unit("/v/freq", "midi"), "midi")
        key = {"path": "/v/key", "kind": "slider", "init": 69.0, "min": 55.0, "max": 100.0}
        freq = {"path": "/v/freq", "kind": "slider", "init": 440.0, "min": 50.0, "max": 2000.0}
        gate = {"path": "/v/gate", "kind": "button", "init": 0.0, "min": 0.0, "max": 1.0}
        bow = {"path": "/v/bow", "kind": "button", "init": 0.0, "min": 0.0, "max": 1.0}
        self.assertEqual(suites.pitch_default_notes(key, "midi"), [[55.0], [65.0], [76.0, 78.0], [86.0], [96.0]])
        self.assertEqual(suites.pitch_default_notes(freq, "hz"), [[32.0], [48.0], [64.0, 66.0], [79.0], [95.0]])
        notes = [[69.0, 71.0], [69.0]]
        at, parts, frames = suites.pitch_score(notes, freq, "hz", gate, [], 1.0, 0.5, 1000)
        self.assertEqual([(p["label"], p["first"], p["last"]) for p in parts],
                         [("69", 500, 1500), ("69~71", 1500, 2500), ("69#2", 3000, 4000)])
        self.assertEqual(frames, 4500)
        writes = [(int(at[i + 1]), at[i + 2]) for i in range(0, len(at), 3)]
        self.assertEqual(writes[0], (500, "/v/freq=440.0"))
        self.assertEqual([w for w in writes if "gate" in w[1]],
                         [(500, "/v/gate=1.0"), (2500, "/v/gate=0.0"), (3000, "/v/gate=1.0"), (4000, "/v/gate=0.0")])
        # a button pressed during the note starts a part, its release does not
        moves = [(0.4, bow, 1.0, 0.0), (0.5, bow, 0.0, 0.0)]
        at, parts, _ = suites.pitch_score([[69.0]], key, "midi", gate, moves, 1.0, 0.5, 1000)
        self.assertEqual([(p["label"], p["first"], p["last"]) for p in parts],
                         [("69", 500, 900), ("69+bow", 900, 1500)])
        # without a gate the notes follow each other
        at, parts, frames = suites.pitch_score(notes, key, "midi", None, [], 1.0, 0.5, 1000)
        self.assertEqual([p["label"] for p in parts], ["69", "69~71", "71~69"])
        self.assertEqual((parts[0]["first"], frames, parts[0]["rested"]), (0, 3000, False))

    def test_resolve(self):
        listed = [{"path": "/a/freq", "kind": "slider"}, {"path": "/b/freq", "kind": "slider"},
                  {"path": "/a/hz", "kind": "bargraph"}]
        self.assertEqual(harness.resolve(listed, "a/freq")["path"], "/a/freq")
        self.assertEqual(harness.resolve(listed, "hz", ("bargraph",))["path"], "/a/hz")
        for name in ("freq", "req", "hz"):
            with self.assertRaises(ValueError):
                harness.resolve(listed, name, ("slider",))


class ClicksTest(unittest.TestCase):
    """The verdicts of clicks, on values as faustprobe gives them (an eighth of the render each)."""

    MOVES = [(0.5, 1.0), (1.0, 0.0), (0.0, 1.0), (1.0, 0.0), (0.0, 1.0), (1.0, 0.0), (0.0, 0.5)]

    def values(self, click, peak=0.0, at=None):
        return {"click": click, "click-at": at or [None] * 8, "sample-peak": [peak] * 8}

    def judge(self, click, shown=49.0, peak=-1.0, still=None):
        run = self.values(click, peak, [None if v is None or v < 6 else 0.25 * k + 0.1 for k, v in enumerate(click)])
        return suites.clicks_judge(run, still or self.values([0.0] * 8), shown, self.MOVES, 26.0)

    def test_schedule(self):
        c = {"path": "/p/gain", "init": 0.5, "min": 0.0, "max": 1.0}
        at, moves = suites.clicks_schedule(c, 96000)
        self.assertEqual(moves, self.MOVES)
        frames = [int(f) for f in at[1::3]]
        self.assertEqual([f * 8 // 96000 for f in frames], list(range(1, 8)))
        self.assertEqual([v.split("=")[1] for v in at[2::3]], ["1.0", "0.0", "1.0", "0.0", "1.0", "0.0", "0.5"])
        # clear of each other's surroundings, and at every phase of a sound that repeats in a jump's eighth
        self.assertGreater(min(np.diff(frames)), 0.1 * 48000)
        for hz in (110.0, 220.0, 440.0, 1000.0, 2000.0):
            turns = np.array(frames) * hz / 48000 % 0.5
            self.assertGreater(np.max(np.abs(np.sin(2 * np.pi * turns))), 0.7, hz)

    def test_names(self):
        ctrls = [{"path": "/p/a/gain"}, {"path": "/p/b/gain"}, {"path": "/p/freq"}]
        self.assertEqual(suites.clicks_names(ctrls), ["/p/a/gain", "/p/b/gain", "freq"])

    def test_shown(self):
        t = np.arange(48000) / 48000
        sine, saw = np.sin(2 * np.pi * 443.7 * t), 2 * (110 * t % 1) - 1
        self.assertAlmostEqual(suites.clicks_shown(sine[:, None]), 49.4, delta=0.1)
        self.assertLess(suites.clicks_shown(0.1 * saw[:, None]), -5.5)
        # the smoothest output counts, a silent one does not
        self.assertAlmostEqual(suites.clicks_shown(np.stack([saw, sine, 0 * t], 1)), 49.4, delta=0.1)
        self.assertEqual(suites.clicks_shown(0 * sine[:, None]), float("inf"))

    def test_verdicts(self):
        found = self.judge([0.0, 30.0, 0.0, 43.0, 0.0, 0.0, 0.0, 0.0])
        self.assertIn("a click of 43 dB when it goes from 0 to 1, at 0.850 s (2 of 7 jumps click)", found["fail"])
        smooth = self.judge([0.0] + [20.0] * 7)
        self.assertEqual((smooth["limit"], "fail" in smooth, "skip" in smooth), (26.0, False, False))
        # a brighter sound: the limit is what a step of half its level reads
        self.assertIn("fail", self.judge([0.0] + [16.0] * 7, shown=21.0))
        self.assertNotIn("fail", self.judge([0.0] + [14.0] * 7, shown=21.0))
        # one that hides everything is not judged, unless the click is there
        self.assertIn("too rough", self.judge([0.0] + [3.0] * 7, shown=-6.0)["skip"])
        self.assertIn("fail", self.judge([0.0] + [40.0] * 7, shown=-6.0))

    def test_summary(self):
        runs = {f"c{i}@48000": {"what": "", "skip": "silent"} for i in range(10)}
        line = suites.clicks_summary({"runs": {"gain@48000": {"what": "", "click": 3.0}, **runs}})
        self.assertEqual(line, "1 of 11 controls judged; not judged, silent: c0, c1, c2, c3, c4, c5, c6, c7 "
                               "and 2 others")

    def test_not_judged(self):
        self.assertIn("changes nothing", self.judge([0.0] * 8, peak=0.0)["skip"])
        self.assertEqual(self.judge([None] * 8, peak=None)["skip"], "silent")
        own = self.values([50.0, 0.0, 0.0, 33.0, 0.0, 0.0, 0.0, 0.0])
        self.assertIn("clicks by itself (33 dB)", self.judge([40.0] * 8, still=own)["skip"])
        # its onset is no click of the program
        onset = self.values([50.0] + [0.0] * 7)
        self.assertNotIn("skip", self.judge([50.0] + [1.0] * 7, still=onset))


class ExampleTest(unittest.TestCase):
    """The suites on examples/faustcheck.json, through `python -m faustcheck`."""

    @classmethod
    def setUpClass(cls):
        cases.load(EXAMPLE)
        harness.find.cache_clear()
        cls.probe, why = harness.find()
        if why:
            raise unittest.SkipTest(why)

    def run_suite(self, *argv):
        return subprocess.run([sys.executable, "-m", "faustcheck", *argv], cwd=REPO,
                              capture_output=True, text=True, timeout=600)

    def test_relative_faustprobe(self):
        # a path relative to the current directory, as a Makefile gives it: the
        # renders run from a temporary directory
        rel = os.path.relpath(self.probe, REPO)
        r = self.run_suite("reinit", EXAMPLE, "--faustprobe", rel)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_list(self):
        r = self.run_suite("list", EXAMPLE)
        self.assertEqual([line.split("\t")[0] for line in r.stdout.splitlines()],
                         ["filter_test", "adsr_test", "comb_test", "voice_test", "level_test"])

    def test_extremes_accepts_the_comb(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = os.path.join(tmp, "r.json")
            r = self.run_suite("extremes", EXAMPLE, "--faustprobe", self.probe, "--json", report)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            with open(report) as f:
                results = {res["test"]: res for res in json.load(f)["results"]}
            self.assertIn("fail", results["comb_test"]["runs"]["max@44100"])
            self.assertNotIn("fail", results["filter_test"]["runs"]["max@44100"])

    def test_an_effect_needs_an_input(self):
        # a feedback that reaches 1.02 at the top of its range: nothing shows without a sound
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "echo.dsp"), "w") as f:
                f.write('process = _ : + ~ (@(100) : *(hslider("fb", 0.5, 0, 1.02, 0.01)));\n')
            conf, report = os.path.join(tmp, "faustcheck.json"), os.path.join(tmp, "r.json")
            with open(conf, "w") as f:
                json.dump({"cases": [{"dsp": "echo.dsp"}], "baselines": {"extremes": "b.json"}}, f)
            with open(os.path.join(tmp, "b.json"), "w") as f:
                json.dump({"accepted": {"echo": {"max": "why"}}}, f)
            for suite in ("extremes", "jumps", "reinit", "long"):
                more = ["--seconds", "4", "--rate", "48000"] if suite == "long" else []
                r = self.run_suite(suite, conf, "--faustprobe", self.probe, "--json", report, *more)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertIn(f"[{suite}] echo: not judged, silent, its inputs at zero", r.stdout)
                self.assertNotIn("no longer needed", r.stdout)
                with open(report) as f:
                    self.assertIn('"skip": "silent', f.read())
                r = self.run_suite(suite, conf, "--faustprobe", self.probe, "--input", "noise", *more)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertNotIn("not judged", r.stdout)
            r = self.run_suite("extremes", conf, "--faustprobe", self.probe, "--input", "noise",
                               "--baseline", os.path.join(tmp, "none.json"))
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("echo (echo.dsp) all at max at 192000 Hz: peak", r.stdout)

    def test_write_baseline_keeps_what_was_not_judged(self):
        # an effect without a sound, then one that does not compile: neither failed nor better
        entry = {"extremes": "max", "jumps": "jump", "reinit": suites.reinit_key(48000, 48000), "sr": "level",
                 "pitch": "held:69", "clicks": "fb"}
        with tempfile.TemporaryDirectory() as tmp:
            conf, path = os.path.join(tmp, "faustcheck.json"), os.path.join(tmp, "b.json")
            with open(conf, "w") as f:
                json.dump({"cases": [{"dsp": "echo.dsp"}]}, f)
            for code in ('process = _ : + ~ (@(100) : *(hslider("fb", 0.5, 0, 1.02, 0.01)));\n', "process = nothing;\n"):
                with open(os.path.join(tmp, "echo.dsp"), "w") as f:
                    f.write(code)
                for suite, key in entry.items():
                    with self.subTest(suite=suite, code=code):
                        with open(path, "w") as f:
                            json.dump({"accepted": {"echo": {key: "why"}}}, f)
                        zero = [] if suite == "pitch" else ["--input", "zero"]
                        r = self.run_suite(suite, conf, "--faustprobe", self.probe, "--baseline", path,
                                           "--write-baseline", *zero)
                        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                        self.assertEqual(baseline.accepted(path), {"echo": {key: "why"}}, r.stdout)

    def test_write_baseline_keeps_what_was_silent_in_long(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "echo.dsp"), "w") as f:
                f.write("process = _ : + ~ (@(100) : *(1.02));\n")
            conf, path = os.path.join(tmp, "faustcheck.json"), os.path.join(tmp, "b.json")
            with open(conf, "w") as f:
                json.dump({"cases": [{"dsp": "echo.dsp"}]}, f)
            old = {"echo": {"kinds": ["growth"], "reason": "why"}}
            with open(path, "w") as f:
                json.dump(old, f)
            r = self.run_suite("long", conf, "--faustprobe", self.probe, "--baseline", path,
                               "--write-baseline", "--seconds", "4", "--rate", "48000")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(baseline.load(path), old, r.stdout)

    def test_extremes_random_finds_two_controls_together(self):
        # a feedback of a - b: within 1 with both at a bound or one alone, 1.2 at opposite bounds
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "two.dsp"), "w") as f:
                f.write('a = hslider("a", 0.5, 0, 1.2, 0.01);\nb = hslider("b", 0.4, 0, 1.2, 0.01);\n'
                        'process = + ~ *(a - b);\n')
            conf, report = os.path.join(tmp, "faustcheck.json"), os.path.join(tmp, "r.json")
            with open(conf, "w") as f:
                json.dump({"cases": [{"dsp": "two.dsp", "options": {"extremes": {"input": "noise"}}}],
                           "baselines": {"extremes": "b.json"}}, f)
            r = self.run_suite("extremes", conf, "--faustprobe", self.probe)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            r = self.run_suite("extremes", conf, "--faustprobe", self.probe, "--random", "60", "--json", report)
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("two (two.dsp) a at max, the rest at min at 44100 Hz: not finite", r.stdout)
            with open(report) as f:
                runs = json.load(f)["results"][0]["runs"]
            self.assertEqual(runs["bounds:+-@44100"]["set"], {"/two/a": 1.2, "/two/b": 0.0})
            r = self.run_suite("extremes", conf, "--faustprobe", self.probe, "--random", "60", "--write-baseline")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            for more in (["--random", "60"], []):  # not rendered: not known to be stale
                r = self.run_suite("extremes", conf, "--faustprobe", self.probe, *more)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertNotIn("no longer needed", r.stdout)
            r = self.run_suite("extremes", conf, "--faustprobe", self.probe, "--write-baseline")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("bounds:+-", baseline.accepted(os.path.join(tmp, "b.json"))["two"])

    def test_jumps_finds_what_extremes_cannot(self):
        # stable at every fixed setting (the sum of the slider's changes stays 0),
        # thousands when the slider moves
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "slew.dsp"), "w") as f:
                f.write('import("stdfaust.lib");\n'
                        'g = hslider("g", 0.5, 0, 1, 0.01);\n'
                        'slew_test = (g - g\') * (ba.time > 0) : abs : *(1000) : +~_;\n')
            conf = os.path.join(tmp, "faustcheck.json")
            with open(conf, "w") as f:
                json.dump({"tests": "*.dsp"}, f)
            r = self.run_suite("extremes", conf, "--faustprobe", self.probe)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            report = os.path.join(tmp, "r.json")
            r = self.run_suite("jumps", conf, "--faustprobe", self.probe, "--json", report)
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            with open(report) as f:
                runs = json.load(f)["results"][0]["runs"]
            self.assertEqual(sorted(runs), ["jump@192000", "jump@44100"])
            self.assertIn("segment", runs["jump@44100"]["fail"])

    def test_jumps_together_for_one_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            conf = os.path.join(tmp, "faustcheck.json")
            demo = os.path.join(REPO, "examples", "demo.dsp")
            with open(conf, "w") as f:
                json.dump({"includes": [os.path.join(REPO, "examples")], "cases": [
                    {"dsp": demo, "process": "filter_test"},
                    {"dsp": demo, "process": "filter_test", "name": "together",
                     "options": {"jumps": {"alone": False}}}]}, f)
            report = os.path.join(tmp, "r.json")
            r = self.run_suite("jumps", conf, "--faustprobe", self.probe, "--json", report)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            with open(report) as f:
                runs = {res["test"]: sorted(res["runs"]) for res in json.load(f)["results"]}
            self.assertEqual(len(runs["filter_test"]), 8)
            self.assertEqual(runs["together"], ["jump@192000", "jump@44100"])
            with open(conf, "w") as f:
                json.dump({"cases": [{"dsp": demo, "process": "filter_test",
                                      "options": {"jumps": {"alonee": False}}}]}, f)
            r = self.run_suite("jumps", conf, "--faustprobe", self.probe)
            self.assertEqual(r.returncode, 2)
            self.assertIn("unknown option(s) of jumps: alonee", r.stderr)

    def test_jumps_on_the_example(self):
        r = self.run_suite("jumps", EXAMPLE, "--faustprobe", self.probe)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("2 not judged", r.stdout)

    def test_sr_on_the_example(self):
        # the comb's delay of 63 samples moves with the rate: accepted by sr-baseline.json
        r = self.run_suite("sr", EXAMPLE, "--faustprobe", self.probe)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        with tempfile.TemporaryDirectory() as tmp:
            r = self.run_suite("sr", EXAMPLE, "--faustprobe", self.probe,
                               "--baseline", os.path.join(tmp, "none.json"))
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("comb_test (demo.dsp) spectrum", r.stdout)
            self.assertNotIn("filter_test", r.stdout)

    def test_sr_finds_a_pole_in_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "rate.dsp"), "w") as f:
                f.write('import("stdfaust.lib");\n'
                        'g = button("gate");\n'
                        'seconds_test = os.osc(1000) * (g : si.smooth(ba.tau2pole(0.05)));\n'
                        'samples_test = os.osc(1000) * (g : si.smooth(0.9999));\n')
            conf = os.path.join(tmp, "faustcheck.json")
            with open(conf, "w") as f:
                json.dump({"tests": "*.dsp"}, f)
            r = self.run_suite("sr", conf, "--faustprobe", self.probe)
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("samples_test (rate.dsp) decay", r.stdout)
            self.assertNotIn("seconds_test", r.stdout.split("\n\n")[0])

    def test_precision(self):
        r = self.run_suite("precision", EXAMPLE, "--faustprobe", self.probe, "--rates", "44100,192000")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "float.dsp"), "w") as f:
                f.write('import("stdfaust.lib");\n'
                        '// a direct form whose poles, 1e-4 from 1, move when rounded to float\n'
                        'tf2_test = no.noise : fi.tf2(1e-9, 2e-9, 1e-9, -1.9998, 0.99980002);\n'
                        '// 1e40 overflows in float only\n'
                        'big_test = os.osc(100) * hslider("g", 1e20, 1, 1e20, 1) * 1e20;\n'
                        'fine_test = no.noise : fi.lowpass(2, 1000);\n')
            conf = os.path.join(tmp, "faustcheck.json")
            with open(conf, "w") as f:
                json.dump({"tests": "*.dsp", "baselines": {"precision": "precision-baseline.json"}}, f)
            r = self.run_suite("precision", conf, "--faustprobe", self.probe, "--rates", "44100,192000")
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("tf2_test (float.dsp): level, level gap", r.stdout)
            self.assertIn("big_test (float.dsp): nonfinite-single, at 44100, 192000 Hz", r.stdout)
            self.assertNotIn("fine_test", r.stdout.split("\n\n")[0])
            r = self.run_suite("precision", conf, "--faustprobe", self.probe, "--rates", "44100,192000",
                               "--write-baseline")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            r = self.run_suite("precision", conf, "--faustprobe", self.probe, "--rates", "44100,192000")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_pitch_on_the_example(self):
        # a portamento of 50 ms, accepted by pitch-baseline.json; the others are no instruments
        r = self.run_suite("pitch", EXAMPLE, "--faustprobe", self.probe)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("[pitch] filter_test: not judged, not an instrument", r.stdout)
        self.assertIn("[pitch] voice_test: 6 notes judged", r.stdout)
        self.assertNotIn("no longer needed", r.stdout)
        with tempfile.TemporaryDirectory() as tmp:
            r = self.run_suite("pitch", EXAMPLE, "--faustprobe", self.probe, "--rates", "44100",
                               "--baseline", os.path.join(tmp, "none.json"))
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("voice_test (demo.dsp) start of the note 45~57 at 44100 Hz: on the pitch asked after",
                          r.stdout)
            self.assertNotIn("held of the note", r.stdout)

    def test_pitch_finds_a_dive_and_reads_the_bargraph(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "dive.dsp"), "w") as f:
                f.write('import("stdfaust.lib");\n'
                        'key = hslider("key", 60, 40, 80, 1);\n'
                        'push = button("push");\n'
                        '// 70 ms, 80 cents down, after each push\n'
                        'dive = ba.if(ba.countdown(int(0.07 * ma.SR), push) > 0, -0.8, 0);\n'
                        'vibrato = 0.6 * os.osc(6);\n'
                        'tone(k) = os.sawtooth(ba.midikey2hz(k)) * en.asr(0.01, 1, 0.05, button("gate"));\n'
                        'steady_test = tone(key) : attach(_, push);\n'
                        'dive_test = tone(key + dive);\n'
                        'vibrato_test = tone(key + vibrato) : attach(_, push);\n'
                        'shown_test = vibrato_test : attach(_, key + vibrato : hbargraph("asked key", 0, 127));\n')
            conf = os.path.join(tmp, "faustcheck.json")
            with open(conf, "w") as f:
                json.dump({"tests": "*.dsp", "options": {"pitch": {
                    "rates": "44100", "notes": "45,64~67", "seconds": 1.0,
                    "at": [[0.5, {"push": 1}], [0.6, {"push": 0}]]}}}, f)
            report = os.path.join(tmp, "r.json")
            r = self.run_suite("pitch", conf, "--faustprobe", self.probe, "--json", report)
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            with open(report) as f:
                runs = {res["test"]: {k: v.get("fail", "") for k, v in res["runs"].items()}
                        for res in json.load(f)["results"]}
            self.assertEqual(len(runs["steady_test"]), 12)  # 3 notes, 3 pushes, start and held
            self.assertFalse(any(runs["steady_test"].values()), runs["steady_test"])
            self.assertEqual([k for k, why in sorted(runs["dive_test"].items()) if why],
                             ["start:45+push@44100", "start:64+push@44100", "start:67+push@44100"])
            self.assertTrue(all(why for k, why in runs["vibrato_test"].items() if k.startswith("held")))
            r = self.run_suite("pitch", conf, "--faustprobe", self.probe, "-k", "shown", "--asked", "asked_key",
                               "--asked-unit", "midi")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            r = self.run_suite("pitch", conf, "--faustprobe", self.probe, "-k", "shown", "--asked", "nothing")
            self.assertEqual(r.returncode, 1)
            self.assertIn("no bargraph nothing", r.stdout)

    def test_clicks_on_the_example(self):
        # two controls are accepted by clicks-baseline.json; the others are rough sounds, or a voice
        if harness._missing(self.probe, "clicks"):
            self.skipTest(f"{self.probe} has no descriptor click")
        r = self.run_suite("clicks", EXAMPLE, "--faustprobe", self.probe)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("[clicks] level_test: 2 of 2 controls judged\n", r.stdout)
        self.assertIn("[clicks] voice_test: 0 of 2 controls judged; not judged, a note writes it: freq, gain", r.stdout)
        self.assertIn("comb_test: 0 of 1 controls judged; not judged, the sound is too rough", r.stdout)
        self.assertNotIn("no longer needed", r.stdout)
        with tempfile.TemporaryDirectory() as tmp:
            none = os.path.join(tmp, "none.json")
            r = self.run_suite("clicks", EXAMPLE, "--faustprobe", self.probe, "--baseline", none)
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("level_test (demo.dsp) trim jumping 0.5 .. 2 at 48000 Hz: a click of", r.stdout)
            self.assertNotIn("volume jumping", r.stdout)
            r = self.run_suite("clicks", EXAMPLE, "--faustprobe", self.probe, "--baseline", none,
                               "--controls", "volume$")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            # held at 0, the volume leaves nothing to hear of the trim
            r = self.run_suite("clicks", EXAMPLE, "-k", "level", "--faustprobe", self.probe, "--baseline", none,
                               "--hold", '{"volume": 0}', "--seconds", "4")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("0 of 1 controls judged", r.stdout)
            r = self.run_suite("clicks", EXAMPLE, "-k", "level", "--faustprobe", self.probe, "--hold", '{"nope": 0}')
            self.assertEqual(r.returncode, 1)
            self.assertIn("no control nope", r.stdout)

    def test_reinit_and_long(self):
        r = self.run_suite("reinit", EXAMPLE, "--faustprobe", self.probe)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        r = self.run_suite("long", EXAMPLE, "--faustprobe", self.probe, "--seconds", "12")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
