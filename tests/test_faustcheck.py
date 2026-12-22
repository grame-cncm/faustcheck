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

from faustcheck import baseline, cases, harness, project, suites  # noqa: E402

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
                         ["filter_test", "adsr_test", "comb_test"])

    def test_extremes_accepts_the_comb(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = os.path.join(tmp, "r.json")
            r = self.run_suite("extremes", EXAMPLE, "--faustprobe", self.probe, "--json", report)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            with open(report) as f:
                results = {res["test"]: res for res in json.load(f)["results"]}
            self.assertIn("fail", results["comb_test"]["runs"]["max@44100"])
            self.assertNotIn("fail", results["filter_test"]["runs"]["max@44100"])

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

    def test_reinit_and_long(self):
        r = self.run_suite("reinit", EXAMPLE, "--faustprobe", self.probe)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        r = self.run_suite("long", EXAMPLE, "--faustprobe", self.probe, "--seconds", "12")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
