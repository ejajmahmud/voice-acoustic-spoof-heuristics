import contextlib
import io
import json
import unittest
from voice_acoustic_spoof_heuristics import (
    AcousticFrame,
    AcousticValidationError,
    SpoofVerdict,
    VoiceSpoofAnalyzer,
    analyze_voice_turn,
)
from voice_acoustic_spoof_heuristics.cli import main


class TestVoiceAcousticSpoofHeuristics(unittest.TestCase):
    def test_bonafide_natural_speech_scores_low(self):
        frames = [
            AcousticFrame(0.0, 24.0, 0.16, 118.0, 0.85, 2.6, 0.01, 0.05),
            AcousticFrame(20.0, 25.2, 0.19, 124.5, 1.12, 3.1, 0.01, 0.04),
            AcousticFrame(40.0, 23.5, 0.14, 115.2, 0.72, 2.2, 0.02, 0.06),
        ]
        report = analyze_voice_turn(frames, turn_id="natural-1")
        self.assertEqual(report.verdict, SpoofVerdict.BONAFIDE)
        self.assertLess(report.risk_score, 0.40)

    def test_ultrasonic_injection_triggers_verdict(self):
        frames = [
            AcousticFrame(0.0, 26.0, 0.18, 120.0, 0.70, 2.4, 0.02, 0.05),
            AcousticFrame(20.0, 26.5, 0.20, 122.0, 0.75, 2.5, 0.24, 0.10),
        ]
        report = analyze_voice_turn(frames, turn_id="ultra-1")
        self.assertEqual(report.verdict, SpoofVerdict.ULTRASONIC_INJECTION)
        self.assertGreaterEqual(report.risk_score, 0.80)

    def test_vocoder_oversmoothing_and_splice_detected_as_spoof_likely(self):
        frames = [
            AcousticFrame(0.0, 32.0, 0.62, 150.0, 0.03, 0.12, 0.04, 0.65),
            AcousticFrame(20.0, 45.0, 0.64, 150.0, 0.03, 0.13, 0.05, 0.75),
            AcousticFrame(40.0, 32.5, 0.61, 150.1, 0.03, 0.12, 0.04, 0.70),
        ]
        report = analyze_voice_turn(frames, turn_id="tts-1")
        self.assertIn(report.verdict, (SpoofVerdict.SPOOF_LIKELY, SpoofVerdict.SUSPICIOUS))
        self.assertGreaterEqual(report.risk_score, 0.40)

    def test_unsorted_timestamps_and_single_frame_handled_cleanly(self):
        frames = [AcousticFrame(40.0, 22.0, 0.15, 130.0, 0.9, 2.5, 0.01, 0.05)]
        report = analyze_voice_turn(frames)
        self.assertEqual(report.frame_count, 1)
        self.assertEqual(report.verdict, SpoofVerdict.BONAFIDE)

    def test_invalid_frame_bounds_and_empty_frames_raise(self):
        with self.assertRaises(AcousticValidationError):
            analyze_voice_turn([])
        with self.assertRaises(AcousticValidationError):
            analyze_voice_turn([AcousticFrame(0.0, 20.0, 1.5, 120.0, 0.5, 1.0)])
        with self.assertRaises(AcousticValidationError):
            VoiceSpoofAnalyzer(suspicious_threshold=0.8, spoof_threshold=0.5)

    def test_cli_demo_mode(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main([])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["verdict"], "ultrasonic_injection")
        self.assertEqual(data["frame_count"], 3)
