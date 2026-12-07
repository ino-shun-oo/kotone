"""Integration / correctness tests of the `kotone` runtime against known-answer references.

Implementation-independent checks (known signals with known answers). Skipped when numpy or
`kotone` is not importable, e.g. under a bare interpreter. Run with the project .venv:
  .venv/Scripts/python -m unittest discover -s tests -t .
"""

import math
import shutil
import unittest
import uuid

from tests.runtime import TMP
from tests.runtime import _support as synth
from tests.runtime import _support as metrics

try:
    import numpy as np
    import kotone.audio as kaudio
    from kotone.audio import features as kfeat
    from kotone.audio.resample import resample
    import kotone.vad as kvad
    import kotone.asr as kasr
    import kotone.prosody as kpros
    AVAILABLE = True
except Exception as exc:  # ImportError, or kotone mid-development
    AVAILABLE, REASON = False, repr(exc)
else:
    REASON = ""


def _sine(f, sr, dur, amp=0.5):
    t = np.arange(int(sr * dur)) / sr
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def _freq_by_zero_crossings(x, sr):
    s = np.signbit(x)
    crossings = np.count_nonzero(s[1:] != s[:-1])
    return crossings / 2 / (len(x) / sr)


@unittest.skipUnless(AVAILABLE, f"kotone/numpy not importable: {REASON}")
class AudioIOTest(unittest.TestCase):
    def setUp(self):
        self.dir = TMP / uuid.uuid4().hex
        self.dir.mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_load_matches_reference_reader(self):
        u = synth.make_utterance(11, duration=2.0, n_segments=1)
        p = self.dir / "a.wav"
        synth.write_wav(p, u.samples)
        x, sr = kaudio.load_audio(str(p))
        ref, _ = synth.read_wav(p)
        self.assertEqual(sr, 16000)
        self.assertEqual(x.dtype, np.float32)
        self.assertEqual(x.ndim, 1)
        self.assertLessEqual(float(np.max(np.abs(x - np.frombuffer(ref, dtype=np.float32)))), 1.5 / 32768)


@unittest.skipUnless(AVAILABLE, f"kotone/numpy not importable: {REASON}")
class ResampleTest(unittest.TestCase):
    def test_frequency_amplitude_length(self):
        for sr_in in (48000, 44100, 22050, 8000):
            x = _sine(440.0, sr_in, 1.0)
            y = resample(x, sr_in, 16000)
            self.assertLessEqual(abs(len(y) - 16000), 1, sr_in)
            core = y[800:-800]  # drop filter edges
            self.assertAlmostEqual(_freq_by_zero_crossings(core, 16000), 440.0, delta=2.0, msg=sr_in)
            rms = float(np.sqrt(np.mean(core ** 2)))
            self.assertAlmostEqual(rms, 0.5 / math.sqrt(2), delta=0.01, msg=sr_in)

    @staticmethod
    def _atten_db(f, sr_in=48000):
        y = resample(_sine(f, sr_in, 1.0), sr_in, 16000)[800:-800]
        return 20 * math.log10((0.5 / math.sqrt(2)) / (float(np.sqrt(np.mean(y ** 2))) + 1e-12))

    def test_anti_aliasing(self):
        # Regression: the resampler once attenuated a 10 kHz tone by only 22.9 dB (fixed 2026-12-07).
        # Tones above the 8 kHz output Nyquist must be strongly attenuated.
        for sr_in in (48000, 44100):
            self.assertGreater(self._atten_db(10000.0, sr_in), 40.0, sr_in)
            self.assertGreater(self._atten_db(8500.0, sr_in), 35.0, sr_in)

    def test_passband_flat(self):
        for sr_in in (48000, 44100):
            self.assertLess(self._atten_db(3000.0, sr_in), 0.2, sr_in)
            self.assertLess(self._atten_db(6000.0, sr_in), 0.5, sr_in)

    def test_identity(self):
        x = _sine(440.0, 16000, 0.5)
        np.testing.assert_allclose(resample(x, 16000, 16000), x, atol=1e-6)


@unittest.skipUnless(AVAILABLE, f"kotone/numpy not importable: {REASON}")
class LogMelTest(unittest.TestCase):
    def test_shape_and_finite(self):
        x = _sine(1000.0, 16000, 1.0)
        m = np.asarray(kfeat.log_mel(x))
        self.assertIn(80, m.shape)
        frames = m.shape[0] if m.shape[1] == 80 else m.shape[1]
        self.assertLessEqual(abs(frames - (1 + 16000 // 160)), 2)
        self.assertTrue(np.all(np.isfinite(m)))

    def test_peak_band_tracks_frequency(self):
        cfg = kfeat.DEFAULT
        fb_centers = []
        mel = lambda f: 2595 * np.log10(1 + f / 700)  # HTK mel (only for ordering)
        for f in (300.0, 1000.0, 3000.0):
            m = np.asarray(kfeat.log_mel(_sine(f, 16000, 0.5)))
            m = m if m.shape[-1] == 80 else m.T
            fb_centers.append(int(np.argmax(m[m.shape[0] // 2])))
        self.assertTrue(fb_centers[0] < fb_centers[1] < fb_centers[2], fb_centers)
        # expected band index from linear mel spacing, within 3 bands
        top = mel(cfg.f_max)
        for f, b in zip((300.0, 1000.0, 3000.0), fb_centers):
            expect = mel(f) / top * (cfg.n_mels + 1) - 1
            self.assertLessEqual(abs(b - expect), 3, (f, b, expect))


@unittest.skipUnless(AVAILABLE, f"kotone/numpy not importable: {REASON}")
class VADProsodyASRTest(unittest.TestCase):
    def test_vad_on_synthetic(self):
        tp = fp = fn = 0
        for u in synth.make_corpus(6, seed=5):
            x = np.frombuffer(u.samples, dtype=np.float32)
            hyp = [(float(s.start), float(s.end)) if hasattr(s, "start") else tuple(s[:2])
                   for s in kvad.detect(x, 16000)]
            f = metrics.frame_prf1(u.segments, hyp, u.duration)
            tp, fp, fn = tp + f["tp"], fp + f["fp"], fn + f["fn"]
        self.assertGreater(metrics.prf1(tp, fp, fn)["f1"], 0.8)

    def test_prosody_f0_against_truth(self):
        gpe, vde = [], []
        for i in range(4):
            u = synth.make_utterance(60 + i, n_segments=2, snr_db=30)
            r = kpros.analyze(np.frombuffer(u.samples, dtype=np.float32), 16000)
            self.assertAlmostEqual(r.hop_s, synth.F0_HOP, places=6)
            d = metrics.pitch_errors(u.f0, [float(v) for v in r.f0])
            gpe.append(d["gpe"])
            vde.append(d["vde"])
        # acceptance thresholds on clean synthetic tones
        self.assertLess(max(gpe), 0.05, gpe)
        self.assertLess(max(vde), 0.15, vde)

    def test_vad_accepts_array_like_and_flags_mock(self):
        u = synth.make_utterance(71, n_segments=1)
        a = kvad.detect(u.samples, 16000)  # array('f')
        b = kvad.detect(list(u.samples), 16000)
        c = kvad.detect(np.frombuffer(u.samples, dtype=np.float32), 16000)
        self.assertEqual([tuple(map(float, (s.start, s.end))) if hasattr(s, "start") else tuple(s[:2]) for s in a],
                         [tuple(map(float, (s.start, s.end))) if hasattr(s, "start") else tuple(s[:2]) for s in c])
        self.assertEqual(len(a), len(b))
        self.assertTrue(hasattr(c, "is_mock"))  # result-level mock flag
        with self.assertRaises(TypeError):
            kvad.detect(object(), 16000)

    def test_asr_interface(self):
        u = synth.make_utterance(70, n_segments=1)
        r = kasr.transcribe(np.frombuffer(u.samples, dtype=np.float32), 16000)
        self.assertIsInstance(r.text, str)
        self.assertIsInstance(r.is_mock, bool)  # mock output must be identifiable


if __name__ == "__main__":
    unittest.main()
