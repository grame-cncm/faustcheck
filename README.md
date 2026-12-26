# faustcheck

Checks for Faust code, shared by the projects that write it: the Faust
standard libraries (faustlibraries) first, then the ports of instruments and
effects to Faust. A pure Python package; it needs `numpy`, `faust`, and for
the suites one of the three implementations of `faustprobe`.

It was born in faustlibraries (`scripts/faustcheck/`, December 2026), where
a dozen scripts each rewrote the same build, baseline, runner and faustprobe
code. It left it so that a port gets, from a case file and nothing else, the
checks the libraries have: controls at their extremes, controls jumping
between their bounds, a second `init()`, long renders in single and double
precision, the same sound at every sample rate, single against double
precision at every rate, the pitch an instrument plays against the one it
is asked for, and the clicks of a control that is not smoothed.

## Install

From PyPI, <https://pypi.org/project/faustcheck/>:

```bash
python3 -m pip install faustcheck
```

or, to work on it, from a clone of <https://github.com/grame-cncm/faustcheck>:

```bash
python3 -m pip install -e faustcheck
```

With the Python 3.9 of Xcode (`/usr/bin/python3`, pip 21.2, setuptools 58),
add `--user`, and for the editable install, which goes through `setup.py
develop`, `--no-build-isolation` too:

```bash
python3 -m pip install --user --no-build-isolation -e faustcheck
```

and one faustprobe of December 2026 or later (it needs `--segment`,
`--check reinit=`, `--points`, `--non-finite`, `--bargraphs`; for `clicks`, one of
23 December 2026, with `--describe-every` and the descriptor `click`):

| Implementation | Where | Found through |
|---|---|---|
| C++ port (libfaust, LLVM JIT) | `tools/faustprobe` in the Faust repository: `make -C tools/faustprobe`; its libfaust must contain commit `407e4d962` | `--faustprobe`, `$FAUSTPROBE_CPP`, `faustprobe-cpp` on the `PATH` |
| faust-rs | `cargo build --release -p cranelift-ffi --bin faustprobe` | `--faustprobe`, `$FAUSTPROBE`, `$FAUST_RS/target/release/faustprobe`, the `PATH` |
| TypeScript (faustwasm) | `@grame/faustprobe` | `--faustprobe`, `$FAUSTPROBE_TS`, the `PATH` |

faustcheck reads the provenance of the faustprobe it finds
(`faustprobe -v --format json`), refuses one that lacks an option the suites
use, and, for the C++ port, checks its libfaust on `ma.isnan` and `ma.isinf`
in `-single`.

## A project's checks in one file

A port describes its programs in a case file, `faustcheck.json` at its
root (`faustcheck/cases.py` documents every key):

```json
{
 "comment": "The voices and effects of the port",
 "includes": ["faust"],
 "faustprobe": "rust",
 "tests": "faust/*_tests.dsp",
 "cases": [{"dsp": "faust/main.dsp", "name": "main"}],
 "baselines": {"extremes": "tests/extremes-baseline.json",
               "jumps": "tests/jumps-baseline.json",
               "reinit": "tests/reinit-baseline.json",
               "long": "tests/long-baseline.json",
               "sr": "tests/sr-baseline.json",
               "precision": "tests/precision-baseline.json",
               "pitch": "tests/pitch-baseline.json",
               "clicks": "tests/clicks-baseline.json"}
}
```

then:

```bash
python -m faustcheck list     faustcheck.json   # the cases
python -m faustcheck extremes faustcheck.json   # controls at their bounds, all and one by one
python -m faustcheck extremes faustcheck.json --input noise --random 60   # an effect, and 60 random settings
python -m faustcheck jumps    faustcheck.json   # controls jumping between their bounds, all and one by one
python -m faustcheck reinit   faustcheck.json   # a second init() equals a fresh instance
python -m faustcheck long     faustcheck.json   # 2 minutes at 192 kHz, single against double
python -m faustcheck sr       faustcheck.json   # the same sound at 44.1, 96 and 192 kHz
python -m faustcheck precision faustcheck.json  # -single against -double, 44.1 to 192 kHz
python -m faustcheck pitch    faustcheck.json   # the pitch played against the pitch asked, note by note
python -m faustcheck clicks   faustcheck.json   # controls that click when they move, one by one
```

Each prints what fails and what its baseline accepts, lists the baseline
entries no longer needed, and exits with 1 on a failure. `-k REGEX` selects
cases; `--json FILE` writes every run; `--write-baseline` records the
current deviations, keeping the reasons already written and marking the new
ones `TODO`: a reason is written by hand, never left as `TODO`. What the run
did not judge (silent, not rendered, not compiled) keeps its entries.
A case may carry its own options of a suite (`"options": {"jumps":
{"alone": false}}`), over the file's. `examples/faustcheck.json` is a small
project, with an accepted deviation.
`docs/porting-method.md` says what a port should check, and with what.

## What each suite judges

`faustcheck/suites.py` gives the details; in short, for each case, every
button and checkbox pressed for the first half of the render (pitch plays
notes instead, clicks holds the buttons):

- **extremes**: every slider and number entry at its minimum, then at its
  maximum, then each alone at each bound, at 44.1 and 192 kHz: the output
  must stay finite, and its peak within 100 times the larger of 1 and the
  default render's peak. `--random N` adds N settings where every control is at
  one of its bounds, drawn at random, the same ones at each run: what two or
  three controls do together. The baseline names such a setting by a sign per
  control, in the order of the user interface (`bounds:+--+`), and the `--json`
  report gives its values;
- **jumps**: the sliders and number entries jumping between their bounds at
  the eighths of the render (default, max, min, max, min, max, min,
  default), all together, then each alone, at 44.1 and 192 kHz: the output
  must stay finite, and its peak within 100 times the largest of 1, the
  default render's peak and the peaks of the renders held at the same
  bounds (a recursive filter, an interpolated delay or a smoother stable at
  every fixed setting, which the state left by one setting throws off at
  the next). One faustprobe run per control and rate: for a program with
  hundreds of controls that takes a minute to compile, `--together` (in the
  case file, a case's `"options": {"jumps": {"alone": false}}`) keeps the
  run where they all jump together;
- **reinit**: 48 kHz after 48 kHz, 192 kHz after 44.1 kHz and 44.1 kHz
  after 192 kHz: the render after a second `init()` must equal a fresh
  instance's, sample for sample (a state `instanceClear()` misses, a table
  filled at the first rate);
- **long**: two minutes at 192 kHz in `-single` and `-double`, per second: a
  non-finite sample, a peak growing beyond 100 times that of the first two
  seconds, subnormal outputs, or a single/double RMS gap that grows beyond
  1% (a float counter stopping at 2^24, a sliding sum accumulating its
  rounding, an undamped rotation losing its amplitude);
- **sr**: two seconds at 44.1, 96 and 192 kHz in `-double`: a duration or a
  frequency must not move with the rate. `no.noise` and `no.multinoise` are
  replaced by sums of 120 sines a semitone apart, the same signal at every
  rate at the level of the noise (white noise is another sequence at each
  rate, and its spectrum moves by 2 to 3 dB by chance alone), and the
  inputs get another such sum. For each output, against the 44.1 kHz
  render: the octave bands from 125 Hz to 4 kHz, one of which must not move
  by more than 1 dB against the others; their level, unchanged or falling
  as white noise of a fixed variance per sample or as impulses of one
  sample do, within 1 dB; and the times at which the envelope reaches
  -20 dB and stays below -20 and -40 dB, within 10 % (40 ms at least). A
  pole, a delay or a coefficient written in samples fails: faustlibraries
  found seven physical models up to 196 cents sharp at 192 kHz, and the
  TX81Z port the 28 Hz DC blocker of its original, at 122 Hz there. A port
  faithful to such an original accepts the deviation in its baseline, with
  that reason. `--noise keep` keeps the library's noises, `--input zero`
  the inputs at zero; the multisine is written into a copy of the
  `noises.lib` of the last `-I` directory that has one (else of
  `faust -dspdir`), given to faustprobe as the last `-I`, and checked on
  `no.noise` before the renders;
- **precision**: one second in `-single` and in `-double` at 44.1, 48, 88.2,
  96, 176.4 and 192 kHz, the inputs the multisine of sr (`--input zero`:
  zero). An output that is not finite fails, and so does a level gap beyond
  1e-3: the largest relative gap between the RMS of an output in single and
  in double precision (a slow phase drift, which no sample-level threshold
  would tolerate, leaves it alone). This is the check the others leave a
  render that is not finite to, and the one that sees a constant gap, which
  `long` does not judge: a direct-form filter whose poles, close to 1, move
  when rounded to float (`fi.tf2` with a pole 1e-4 from 1: 43 % off). Its
  baseline has faustlibraries' format: `expected` (outputs that differ by
  definition, with the reason), `nonfinite` (the rates where `-single` may be
  non-finite), `level` (the worst gap accepted, times `margin`);
- **pitch**: the notes of an instrument, at 44.1 and 192 kHz: every 5 ms, the
  pitch played against the pitch asked (*The pitch of an instrument*, below);
- **clicks**: each slider and number entry alone, jumping between its bounds while
  the program sounds, at 48 kHz: the jump must not be heard as a click (*Controls that
  click*, below).

**What the inputs get.** `sr` and `precision` feed them a multisine, `clicks` a
sine. `extremes`, `jumps`, `reinit` and `long` leave them at zero unless
`--input` says otherwise, and an effect is then silent, whatever it does wrong:
an echo whose feedback exceeds 1 passes the four. A silent render is said not to
be judged:

```
[extremes] echo: not judged, silent, its inputs at zero (--input noise gives them a sound)
```

Give an effect a sound, on the command line or in its case (`"options":
{"extremes": {"input": "noise"}, "jumps": {"input": "noise"}, ...}`). `noise` is
a white noise, the same at every render, another one on each input; any other
value goes to faustprobe's `--in` as it is (`impulse`, whose decay `long` follows
into subnormal numbers, `sine:440`, `file:PATH`, from the root of the project).

A render that is not finite with the default controls is not judged by
extremes, jumps and reinit: that is the business of precision; nor is a
jump whose held bounds are not finite: extremes reports them; nor by sr a
render that is silent or not finite at one rate: precision judges them. pitch
does not judge a render that is not finite either.

### The pitch of an instrument

A string that loses its pitch for 60 ms at each stroke, or dives by 94 cents
for a tenth of a second in a held note, passes the other suites, and an
average over the notes, or the median of one, hides it: the port of a violin
had both defects until it was compared by ear with another violin. `pitch`
follows each note from end to end.

**What is judged.** A program that has the controls of Faust's polyphony,
`freq` (Hz) or `key` (MIDI), and `gate`. Any other is *not judged*, and the
output says so: the `freq` of a filter asks for no pitch. `"note"` names the
control when it has another name, or when there is no gate (the notes then
follow each other).

**What is played.** Five notes across the range of that control (within E1,
41 Hz, and C7, 2.1 kHz), each held 1.5 s after 0.5 s of rest, the third
slurred to the one a tone above. `"notes": "55,62,69~71"` gives others, in
MIDI keys, `~` for a slur. `"at"` moves controls during every note, in seconds
from its start, and a button pressed there (a new stroke of the bow) starts a
part of its own. `"settings"` plays the notes with other settings of the
controls, each under its name:

```json
{"dsp": "dsp/violin.dsp", "options": {"pitch": {
  "at": [[0.8, {"bow_change": 1}], [0.85, {"bow_change": 0}]],
  "settings": {"default": {}, "far": {"Bow_position": 25, "Bow_pressure": 75}}}}}
```

**The pitch asked** is that of the note control. An instrument with a vibrato
or slides between notes moves away from it on purpose: give it a bargraph of
the pitch it asks of its oscillator or string at each moment (`"asked":
"asked_pitch"`, in Hz, or `"asked_unit": "midi"`; 0 when none is asked), or a
larger `cents`.

**The pitch played** is the lag, within 1.2 semitone of the period asked, at
which the sound repeats best (`metrics.pitch_near`), over 18 ms or 2.2
periods if they are longer (53 ms for a note at 41 Hz), within 2 cents. A
sound that also repeats in a half, a third or a fifth of that period plays a
harmonic of the pitch asked, and is counted off by an octave or more. A sound
an octave below, or more than 1.2 semitone away, has *no clear pitch* there,
and neither has a tone with a noise less than 6 dB under it (`clarity`).

**The verdict**, for each note alone:

- `start`: the time from its first sound to the pitch asked, held for 25 ms,
  is at most 60 ms, or five periods if they are longer (`start`). A frequency
  smoothed by `si.smoo` fails: from another octave it takes 70 ms;
- `held`: after that, the sound is off the pitch by more than 30 cents
  (`cents`), or without a clear pitch, for at most 2 % of the time (`held`).
  The message gives both shares, the longest stretch, and the worst gap with
  its time.

**What is not judged** is said, never counted as in tune: a line per case
gives the time that is silent (40 dB under the loudest moment of the note),
the time under another note (what still sounded just before the note is less
than 12 dB under it: a longer `gap` lets it end; or the bargraph `"voices"`,
the number of notes that sound, is above 1), the time with no pitch asked, and
the notes not judged at all. Two notes that sound together without the suite
knowing it (a slur to another string while the first one rings) have no clear
pitch as soon as they are about as loud: such a program needs `voices`.

The baseline accepts a deviation by note, at every rate: `start:55`,
`held:69~71`, `start:55+bow_change`, `held:55:far` for a setting.

### Controls that click

`jumps` asks that a control does not make the output explode; a gain read as it is
passes it, and clicks each time an automation, a preset or a mouse moves it.

**What is rendered.** Two seconds for each slider and number entry, which jumps to its
bounds in the middle of the sound, one jump every quarter of a second (max, min, max, min,
max, min, default), the others at their default. The inputs get a sine of 443.7 Hz, since
a step shows in a smooth sound only (`--input`, as faustprobe's `--in`); the buttons are held, the
checkboxes left as they are (a bypass would hide everything), and `"hold": {"wet": 1}`
holds other controls at a value.

**What is judged.** faustprobe's descriptor `click`: the largest second difference of the
output against those from 2 to 50 ms around it. A gain, a delay or a dry/wet mix that is not
smoothed reads 40 to 50 dB there, an unsmoothed cutoff 35; through `si.smoo`, all read 21 at
most. The limit is 26 dB (`db`). In a brighter sound a step shows less: the limit is then what a
step of half its level reads, 12 dB at least.

**What is not judged** is said, with the reason, never counted as smooth: a control that
a note writes (`freq`, `key`, `gain`, `velocity`..., in a program that has a `gate`), that
changes nothing with the others at their default (an effect whose mix is at 0: `hold`), a
sound that is silent, that clicks by itself, or too rough to show a click. A sawtooth and
a noise hide any step: give the effect another `--input`, or check the control on a
smoother sound.

A selector between two sounds jumps by design: the baseline accepts it, by the name of the
control (`"voice": {"mode": "a choice, not a movement"}`), or `"controls"`, a regex on the paths,
leaves it out. An unsmoothed cutoff can pass in a bright sound, where its transient is weaker
than the sound's own edges.

**The implementation matters in `-single`.** The LLVM backend (the C++ port)
does not write the smoothers by their error as the C and C++ generators do
(Faust 727996a11), so that a long `-single` render of a program with a
smoothed frequency drifts where the C++ build does not; and a C++ build at
`-O2` on arm64 fuses multiply-adds, which faustprobe does not. A project
whose product is C++ code checks its long renders with its own build
(faustlibraries does, with `faustcheck.build`), or accepts the backend's
drifts in its baseline with that reason.

## The modules

| Module | Contents |
|---|---|
| `project` | the project checked: root, `-I` directories, test files, sources that invalidate a build, architecture, faustprobe implementation; `configure()` once |
| `cases`, `__main__` | the case file and `python -m faustcheck` |
| `suites` | the generic checks: `extremes` (`extremes_random`), `jumps`, `reinit`, `long` (`long_rows`, `long_analyse`), what their inputs get and when they are not judged (`excitation`, `silent`), `sr` (`sr_describe`, `sr_compare`, the multisine `noise_lib`, `noise_input`), `precision` (`precision_measure`, `precision_verdict`, `precision_baseline`), `pitch` (`pitch_score`, `pitch_measure`, `pitch_verdict`), `clicks` (`clicks_shown`, `clicks_judge`) |
| `harness` | a test rendered by faustprobe with the schedule of faustlibraries' harnesses; finding and checking faustprobe; the controls in the order of the user interface (`faust -json`), their exact values (faustprobe) |
| `baseline` | the two baseline formats, `{"comment", "accepted": {case: {key: reason}}}` and `{case: {"kinds", "reason"}}`, and their rule (precision's own format is `suites.precision_baseline`'s) |
| `runner` | the options, thread pool, verdict loop, `--json` report and exit status of a script that checks every test |
| `specs` | the `*_test` definitions of the project's test files, `-k`; the symbols of faustlibraries' split JSON export |
| `build` | the AOT build of a test with the project's architecture, stamped with its commands and compiler versions, and its renders |
| `tools`, `probe` | faust-rs's faustprobe: finding it, running it from a directory without libraries, its JSON, `.npy` and `--freqresp` |
| `metrics` | spectral peak, cents, RMS, alias ratio, the pitch near an asked one (`pitch_near`) |

A script of a project configures it, then uses the modules:

```python
import faustcheck
faustcheck.configure(root=ROOT, includes=[ROOT, ROOT / "dx7"],
                     sources=["*.lib", "dx7/*.lib"], tests="tests/*.dsp",
                     arch=ROOT / "arch" / "precision_arch.cpp",
                     build_dir=ROOT / "tests" / "build-precision", faustprobe="c++")
from faustcheck import runner, suites
```

## Releasing

`.github/workflows/publish.yml` runs the tests on every push (Python 3.9 and
3.12, without faustprobe), builds the package and checks it with `twine check
--strict`. On a tag `vX.Y.Z` it also publishes it on PyPI by Trusted
Publishing: the PyPI project trusts this repository, this workflow and the
GitHub environment `pypi`, and no token is stored anywhere. A release is:

1. raise `__version__` in `faustcheck/__init__.py` (setup.cfg reads it),
   commit;
2. `git tag vX.Y.Z` and push the tag; the workflow refuses a tag that is not
   the package's version.

## License

MIT (`LICENSE`).

## Changing faustcheck

A change here is a change in every project that uses it: it must keep their
verdicts. Run the tests (`python -m unittest discover -s tests`, with a
faustprobe for the suites), then, in faustlibraries, record the output and
the `--json` report of each `make` target that uses the package before the
change and after, and compare them. That is how the package was extracted,
in December 2026. Every option of faustprobe it relies on exists in the
three implementations (a faustprobe change goes into all three in the same
batch): when one is added, add it to `harness._NEEDED`, or to `harness._NEEDED_BY`
when one suite alone needs it, so that an older faustprobe still runs the others.
