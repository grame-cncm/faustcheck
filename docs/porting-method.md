# Porting method: what a port to Faust checks, and with what

A port rewrites in Faust an instrument or an effect that exists elsewhere: a
C++ engine, a firmware, a Cmajor patch, a gen~ export, a plugin. Two
questions decide whether it is done, and they need different tools:

1. **Does it sound like the original?** That is the port's own business: its
   reference, its tolerances, its cases. faustcheck does not answer it.
2. **Does it hold as a Faust program?** At every setting, after a second
   `init()`, for minutes, in single precision, at 44.1 and 192 kHz. These
   questions are the same for every port, and before December 2026 no port
   asked all of them (audit of the test harnesses, December 2026: no port
   measured a drift, only one counted subnormals, none pushed every slider to
   its bounds, none had a baseline). faustcheck asks them from a case file.

This page says what to check in each layer, which faustprobe to render with,
and which `make` targets a port gets.

## 1. Fidelity to the original: the port's own checks

Keep these in the port's repository; faustcheck only provides the plumbing
(`faustcheck.probe`, `faustcheck.metrics`, `faustcheck.baseline`):

- **A reference render** from the original: its C++ built with
  `-ffp-contract=off` (a fused multiply-add changes the last bits, then the
  chaotic parts), its Cmajor (`cmaj render`), its gen~ export with its noise
  made deterministic.
- **A tolerance in dB of the reference's peak**, written once, with its
  reason (−60 dB for a synthesizer whose oscillators are free to drift by an
  ulp, −180 dB for a bit-exact translation), and the first frame beyond it.
- **A fallback for chaotic references**: when a perturbation of 1e-9 already
  moves the reference beyond the tolerance (feedback FM, a self-oscillating
  filter), compare descriptors (`faustprobe --describe`: loudness, attack,
  decay, centroid) to the spread of a few perturbed references instead of
  samples.
- **The cases**: presets, notes, scenarios: what the original is used for.

## 2. Robustness as a Faust program: faustcheck's suites

A case file at the root of the port (`faustcheck/cases.py` documents it)
names its programs; a voice is checked alone, as faustprobe renders it, and
the effect apart:

```json
{
 "comment": "The voice and the effect of the port",
 "includes": ["dsp"],
 "faustprobe": "rust",
 "cases": [{"dsp": "dsp/voice.dsp", "name": "voice"},
           {"dsp": "dsp/effect.dsp", "name": "effect",
            "options": {"extremes": {"input": "noise", "random": 60}, "jumps": {"input": "noise"},
                        "reinit": {"input": "noise"}, "long": {"input": "noise"}}}],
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

A case whose controls are counted in hundreds and whose compilation takes a
minute (the FableSynth voice: 413 controls, faust-rs) gets
`"options": {"jumps": {"alone": false}}`: `jumps` then renders all its
controls jumping together, not each alone, which would take hours.

An effect gets a sound (`"input": "noise"`): `extremes`, `jumps`, `reinit` and
`long` leave the inputs at zero by default, and a silent effect shows none of its
defects. They say so (*not judged, silent*). `sr` and `precision` feed the inputs a
multisine, `clicks` a sine.

Each case is rendered with every button and checkbox (a voice's `gate`) pressed
for the first half of the render; `pitch` plays notes instead, and `clicks`
holds the buttons. Then:

| Suite | What it catches | Cost (TX81Z voice + effect, C++ port) |
|---|---|---|
| `extremes` | a slider or entry at a bound, alone or with all the others, that makes the output non-finite or 100 times louder than the default (a division by a bound, a filter unstable at its highest frequency, a feedback reaching 1); with `--random N`, the same for N settings where every control is at a bound drawn at random (two gains in a loop, each harmless alone) | 220 renders, 2 s |
| `jumps` | the same controls jumping between their bounds at the eighths of the render, all together and one at a time: a recursive filter, an interpolated delay or a smoother that is stable at every fixed setting and thrown off by the state another setting left (a non-finite output, or 100 times the level of the default and of the held bounds) | 110 renders, 28 s with faust-rs |
| `reinit` | a state `instanceClear()` misses, a table filled at the first rate: a host that changes rate gets another sound than a fresh instance | 6 renders, 1 s |
| `long` | in two minutes at 192 kHz, `-single` against `-double`: a non-finite sample, a growth, subnormal outputs (a CPU cost on hosts without flush-to-zero), a drift (a float phase or counter, a sliding sum, a rotation that loses its amplitude) | 4 renders, 3 s |
| `sr` | two seconds at 44.1, 96 and 192 kHz in `-double`, the noises and the inputs made the same signal at every rate: a pole, a delay or a coefficient written in samples, which moves a resonance, a cutoff or a decay with the rate (the octave bands from 125 Hz to 4 kHz moving by 1 dB against each other, their level, the envelope's times) | 6 renders, 2 s |
| `precision` | one second in `-single` and `-double` at six rates from 44.1 to 192 kHz: an output that is not finite, or a gap between the RMS levels of the two beyond 1e-3 (a direct-form filter whose poles near 1 move when rounded to float, a sum that loses its small terms): what the port ships in float, a plugin or a web page, against what it computes in double | 24 renders, 3 s |
| `pitch` | an instrument only (`freq` or `key`, and `gate`): notes at 44.1 and 192 kHz, the pitch played against the pitch asked every 5 ms, the start of each note and its held part apart: a string crushed by its bow at each stroke, a note that dives while it is held, a frequency smoothed over 70 ms, a delay line tuned for one rate (more than 30 cents for more than 2 % of a held note, or more than 60 ms before the pitch asked) | 6 renders, 27 s (a violin with 3 settings, faust-rs) |
| `clicks` | each slider and entry alone, jumping between its bounds while the program sounds: a gain, a cutoff, a delay or a mix that is not smoothed, heard as a click when an automation or a preset moves it (a jump of the samples 26 dB above those around it). A control that a note writes, that changes nothing, or whose sound hides a click is said not to be judged | 55 renders, 1 s with faust-rs |

On a first run, a port usually finds something. The TX81Z port, tried in
December 2026, passed `extremes` and `reinit` (and `jumps`, added later),
and its voice failed `long`; `sr`, added later still, found the DC blocker
of its effect at 28 Hz at 44.1 kHz and 122 Hz at 192 kHz (a pole of 0.996,
as in the original):
with the gate held and the default controls it decays to 3e-33 and outputs
727 534 subnormal samples in ten seconds of `-single`, with faust-rs and
with libfaust alike. Each failure is either fixed, or accepted in the
suite's baseline with its reason (`--write-baseline` marks a new entry
`TODO`; a reason is written by hand). A fix that makes an entry unnecessary
removes it: faustcheck lists the entries no longer needed.

`pitch`, added later still, comes from the port of a physically modelled violin
(faust-violin, December 2026). It passed the six suites of the time, and its notes
were in tune on the average; yet the string lost its pitch at each new stroke
and dived in held notes when the bow pressed hard. Over 72 notes, with the bow
far from the bridge for two thirds of them, the held parts were off the pitch
asked for 13.8 % of the time (98.5 % for the worst note), and for 0.2 % (3.3
%) once the force of the bow followed its speed. Two lessons for a case file:
play the notes with more than the default settings (`settings`), since the
defect was slight there; and show the pitch asked on a bargraph (`asked`) when
the instrument has a vibrato, 20 cents wide here for a tolerance of 30.

`clicks` (December 2026) says which of the controls an automation can move. On
its first run it passed the violin and found the output volume of the TX81Z
port's effect read as it is (49 dB). A voice has many controls that belong to
a patch and are not meant to move while it sounds (an algorithm, the ratio of
an operator): `controls`, a regex in the options of the case, keeps those a
player moves; and the controls said to change nothing are worth a look, some
may be connected to nothing.

Also run, once per change of the DSP, faustprobe's own checks:
`faustprobe --check all` (`block`: the output does not depend on the block
size; `reset`: `instanceClear()` restores the first render; `width`: the
render in the other precision agrees; `determinism`: a second compilation, rendered
in another process, gives the same samples).

## 3. Which faustprobe renders

The three implementations answer the same options (a faustprobe change goes
into all three in the same batch), but they are three compilers. Choose the
one that builds what the port ships, in its case file (`"faustprobe"`):

| The port ships | Render with | Why |
|---|---|---|
| a faust-rs program (native, `faust-rs -cn`) | `rust` (faust-rs, Cranelift) | the compiler the users run |
| C++ from `faust` (JUCE, a plugin, an embedded target) | `c++` (the C++ port: libfaust, LLVM JIT) | libfaust's front end and its signal normalization |
| a web page (faustwasm) | `typescript` | the WebAssembly the page runs |
| nothing in particular | `any` | whichever is installed |

The renderer matters in `-single`, and for `long` above all. The LLVM
backend does not write the smoothers of `si.smoo` by their error as the C
and C++ generators do (Faust 727996a11), so a long `-single` render of a
program with a smoothed frequency drifts with the C++ port where the C++
build does not; and a C++ build at `-O2` on arm64 fuses multiply-adds,
which none of the faustprobes does. A port whose product is C++ code
checks its long renders with its own build too, or accepts the backend's
drifts with that reason. faustlibraries, whose product is the C++ that
`faust` generates, renders `extremes` and `reinit` with the C++ port, and `jumps`,
`long` and `sr` with its AOT build (`jumps` compiles once per control with a
faustprobe: its 13066 runs take 1949 s, against 795 s built, for the same
verdicts; `sr` takes 368 s with the port, 145 s with its builds made and
1125 s when they are all made anew, for the same verdicts).

## 4. The make targets

```make
FAUSTCHECK ?= python3 -m faustcheck

check-extremes:
	$(FAUSTCHECK) extremes faustcheck.json --json test-results/extremes.json
check-jumps:
	$(FAUSTCHECK) jumps faustcheck.json --json test-results/jumps.json
check-reinit:
	$(FAUSTCHECK) reinit faustcheck.json --json test-results/reinit.json
check-long:
	$(FAUSTCHECK) long faustcheck.json --json test-results/long.json
check-sr:
	$(FAUSTCHECK) sr faustcheck.json --json test-results/sr.json
check-precision:
	$(FAUSTCHECK) precision faustcheck.json --json test-results/precision.json
check-pitch:
	$(FAUSTCHECK) pitch faustcheck.json --json test-results/pitch.json
check-clicks:
	$(FAUSTCHECK) clicks faustcheck.json --json test-results/clicks.json
check-robust: check-extremes check-jumps check-reinit check-long check-sr check-precision check-pitch check-clicks
```

`check-robust` belongs next to the port's fidelity target (`check`,
`parity`, `compare`): both run before a commit that changes the DSP. A
`-k REGEX` restricts a run to some cases; `--seconds`, `--rate` and the other
options of a suite can be set for a project in the case file's `options`.

## 5. What a port has to install

```bash
python3 -m pip install faustcheck   # Xcode's Python 3.9: --user
```

and the faustprobe of its case file (README.md, *Install*). A port that
must stay free of a Python dependency (a reference implementation for an
article) keeps its own scripts: faustcheck is for the ports that are
maintained.

## 6. Not yet in faustcheck

The audit planned one more suite than those above; it is still a
faustlibraries script (`scripts/check_*.py`), built for its tests:

- **reference with a chaos fallback**: section 1, written once.

A port that needs it now writes it with faustcheck's modules; when two
ports have written it, it moves here.
