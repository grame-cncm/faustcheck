// The cases of examples/faustcheck.json: three small programs.
import("stdfaust.lib");

// a gain and a resonant lowpass, both bounded at every setting
filter_test = no.noise * hslider("gain", 0.5, 0, 1, 0.01)
    : fi.resonlp(hslider("freq", 1000, 50, 10000, 1), hslider("q", 1, 0.5, 20, 0.1), 1);

// an envelope, its gate pressed for the first half of the render
adsr_test = os.osc(440) * en.adsr(0.01, 0.1, 0.7, 0.2, button("gate"));

// a feedback gain that reaches 1 at the top of its range: grows at the extreme
comb_test = no.noise * 0.1 : fi.fb_comb(64, 63, 1, hslider("fb", 0.5, 0, 1.2, 0.01));
