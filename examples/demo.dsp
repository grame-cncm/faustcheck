// The cases of examples/faustcheck.json: five small programs.
import("stdfaust.lib");

// a gain and a resonant lowpass, both bounded at every setting
filter_test = no.noise * hslider("gain", 0.5, 0, 1, 0.01)
    : fi.resonlp(hslider("freq", 1000, 50, 10000, 1), hslider("q", 1, 0.5, 20, 0.1), 1);

// an envelope, its gate pressed for the first half of the render
adsr_test = os.osc(440) * en.adsr(0.01, 0.1, 0.7, 0.2, button("gate"));

// a feedback gain that reaches 1 at the top of its range: grows at the extreme
comb_test = no.noise * 0.1 : fi.fb_comb(64, 63, 1, hslider("fb", 0.5, 0, 1.2, 0.01));

// a voice that slides to each note: a portamento of 50 ms, which pitch reports
voice_test = os.sawtooth(hslider("freq", 440, 50, 2000, 0.01) : si.smooth(ba.tau2pole(0.05)))
    * hslider("gain", 0.5, 0, 1, 0.01) * en.asr(0.01, 1, 0.1, button("gate"));

// an effect: a volume that is smoothed, a trim that is not, which clicks reports
level_test = _ * (hslider("volume", 0.5, 0, 1, 0.01) : si.smoo) * hslider("trim", 1, 0.5, 2, 0.1);
