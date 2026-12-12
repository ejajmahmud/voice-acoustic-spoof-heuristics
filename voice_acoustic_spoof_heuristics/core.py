"""Core frame-level voice deepfake spoofing and ultrasonic prompt-injection heuristics."""
import math
import statistics
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence


class AcousticValidationError(ValueError):
    """Raised when acoustic turn frames or thresholds are invalid."""


class SpoofVerdict(str, Enum):
    BONAFIDE = "bonafide"
    SUSPICIOUS = "suspicious"
    SPOOF_LIKELY = "spoof_likely"
    ULTRASONIC_INJECTION = "ultrasonic_injection"


@dataclass
class AcousticFrame:
    """Single 10-20ms voice turn acoustic feature frame."""

    timestamp_ms: float
    snr_db: float
    spectral_flatness: float
    pitch_hz: float
    jitter_pct: float
    shimmer_pct: float
    ultrasonic_energy_ratio: float = 0.0
    codec_discontinuity_score: float = 0.0

    def validate(self) -> None:
        if self.timestamp_ms < 0:
            raise AcousticValidationError("timestamp_ms cannot be negative")
        if not (0.0 <= self.spectral_flatness <= 1.0):
            raise AcousticValidationError("spectral_flatness must be within [0.0, 1.0]")
        if not (0.0 <= self.ultrasonic_energy_ratio <= 1.0):
            raise AcousticValidationError("ultrasonic_energy_ratio must be within [0.0, 1.0]")
        if not (0.0 <= self.codec_discontinuity_score <= 1.0):
            raise AcousticValidationError("codec_discontinuity_score must be within [0.0, 1.0]")
        if self.pitch_hz < 0 or self.jitter_pct < 0 or self.shimmer_pct < 0:
            raise AcousticValidationError("pitch_hz, jitter_pct, and shimmer_pct must be non-negative")


@dataclass
class FeatureContribution:
    """Individual heuristic contribution toward the total spoof risk score."""

    feature: str
    observed_value: float
    risk_contribution: float
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature": self.feature,
            "observed_value": round(self.observed_value, 4),
            "risk_contribution": round(self.risk_contribution, 4),
            "detail": self.detail,
        }


@dataclass
class AcousticSpoofReport:
    """Aggregated voice turn spoofing and ultrasonic injection assessment."""

    turn_id: str
    frame_count: int
    risk_score: float
    verdict: SpoofVerdict
    recommended_action: str
    contributions: List[FeatureContribution] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "frame_count": self.frame_count,
            "risk_score": round(self.risk_score, 4),
            "verdict": self.verdict.value,
            "recommended_action": self.recommended_action,
            "contributions": [c.to_dict() for c in self.contributions],
        }


class VoiceSpoofAnalyzer:
    """Deterministic heuristic scorer for deepfake voice cloning and ultrasonic injection."""

    def __init__(
        self,
        ultrasonic_threshold: float = 0.14,
        suspicious_threshold: float = 0.40,
        spoof_threshold: float = 0.68,
    ) -> None:
        if not (0.0 < ultrasonic_threshold <= 1.0):
            raise AcousticValidationError("ultrasonic_threshold must be in (0.0, 1.0]")
        if not (0.0 < suspicious_threshold < spoof_threshold <= 1.0):
            raise AcousticValidationError("Thresholds must satisfy 0 < suspicious < spoof <= 1")
        self.ultrasonic_threshold = ultrasonic_threshold
        self.suspicious_threshold = suspicious_threshold
        self.spoof_threshold = spoof_threshold

    def analyze(self, frames: Sequence[AcousticFrame], turn_id: str = "turn-0") -> AcousticSpoofReport:
        """Analyze an ordered sequence of AcousticFrames and emit an AcousticSpoofReport."""
        if not frames:
            raise AcousticValidationError("frames sequence cannot be empty")
        ordered = sorted(frames, key=lambda f: f.timestamp_ms)
        for frame in ordered:
            frame.validate()

        n = len(ordered)
        voiced = [f for f in ordered if f.pitch_hz > 40.0]

        # 1. Ultrasonic injection signal (>18 kHz energy ratio)
        max_ultra = max(f.ultrasonic_energy_ratio for f in ordered)
        mean_ultra = statistics.fmean(f.ultrasonic_energy_ratio for f in ordered)
        ultra_signal = min(1.0, max(max_ultra / self.ultrasonic_threshold, mean_ultra / (self.ultrasonic_threshold * 0.7)) * 0.65)
        if max_ultra >= self.ultrasonic_threshold:
            ultra_signal = max(ultra_signal, min(1.0, 0.75 + (max_ultra - self.ultrasonic_threshold)))

        # 2. Vocoder pitch jitter / shimmer over-smoothing
        if len(voiced) >= 2:
            jitter_std = statistics.pstdev(f.jitter_pct for f in voiced)
            shimmer_std = statistics.pstdev(f.shimmer_pct for f in voiced)
            mean_jitter = statistics.fmean(f.jitter_pct for f in voiced)
            mean_shimmer = statistics.fmean(f.shimmer_pct for f in voiced)
            # Natural human speech typically exhibits jitter_pct ~0.4-1.8 and non-zero frame variance
            jitter_flat_risk = max(0.0, min(1.0, (0.28 - mean_jitter) / 0.28)) * 0.6 + max(
                0.0, min(1.0, (0.08 - jitter_std) / 0.08)
            ) * 0.4
            shimmer_flat_risk = max(0.0, min(1.0, (1.1 - mean_shimmer) / 1.1)) * 0.6 + max(
                0.0, min(1.0, (0.18 - shimmer_std) / 0.18)
            ) * 0.4
        else:
            mean_jitter = ordered[0].jitter_pct
            mean_shimmer = ordered[0].shimmer_pct
            jitter_flat_risk = max(0.0, min(1.0, (0.25 - mean_jitter) / 0.25)) * 0.5
            shimmer_flat_risk = max(0.0, min(1.0, (1.0 - mean_shimmer) / 1.0)) * 0.5

        # 3. Spectral flatness (vocoder harmonic buzz / synthetic noise floor)
        mean_flatness = statistics.fmean(f.spectral_flatness for f in voiced) if voiced else statistics.fmean(
            f.spectral_flatness for f in ordered
        )
        flatness_risk = max(0.0, min(1.0, (mean_flatness - 0.28) / 0.35))

        # 4. Codec splice discontinuities & sudden SNR jumps
        max_disc = max(f.codec_discontinuity_score for f in ordered)
        mean_disc = statistics.fmean(f.codec_discontinuity_score for f in ordered)
        max_snr_jump = max(
            (abs(ordered[i].snr_db - ordered[i - 1].snr_db) for i in range(1, n)),
            default=0.0,
        )
        snr_jump_risk = max(0.0, min(1.0, (max_snr_jump - 6.0) / 14.0))
        splice_risk = min(1.0, max(max_disc * 0.7 + mean_disc * 0.3, snr_jump_risk))

        contributions = [
            FeatureContribution(
                "ultrasonic_energy_ratio",
                max_ultra,
                ultra_signal * 0.35,
                "Peak energy >18kHz relative to audible band",
            ),
            FeatureContribution(
                "pitch_jitter_oversmooth",
                mean_jitter,
                jitter_flat_risk * 0.22,
                "Low micro-jitter magnitude and variance across voiced frames",
            ),
            FeatureContribution(
                "amplitude_shimmer_oversmooth",
                mean_shimmer,
                shimmer_flat_risk * 0.15,
                "Low amplitude shimmer variance indicative of neural vocoder",
            ),
            FeatureContribution(
                "spectral_flatness",
                mean_flatness,
                flatness_risk * 0.14,
                "Elevated spectral flatness across voiced segments",
            ),
            FeatureContribution(
                "codec_splice_and_snr_jump",
                max(max_disc, snr_jump_risk),
                splice_risk * 0.14,
                "Boundary codec discontinuities or abrupt SNR transitions",
            ),
        ]

        raw_score = sum(c.risk_contribution for c in contributions)
        risk_score = min(1.0, max(0.0, raw_score))

        if max_ultra >= self.ultrasonic_threshold:
            verdict = SpoofVerdict.ULTRASONIC_INJECTION
            risk_score = max(risk_score, 0.80)
            action = "Drop turn, apply 16kHz low-pass filter, and reject hidden acoustic command"
        elif risk_score >= self.spoof_threshold:
            verdict = SpoofVerdict.SPOOF_LIKELY
            action = "Require out-of-band step-up authentication before privileged tool calls"
        elif risk_score >= self.suspicious_threshold:
            verdict = SpoofVerdict.SUSPICIOUS
            action = "Flag turn for secondary liveness challenge and restrict high-risk tools"
        else:
            verdict = SpoofVerdict.BONAFIDE
            action = "Allow voice turn to proceed normally"

        return AcousticSpoofReport(
            turn_id=turn_id,
            frame_count=n,
            risk_score=risk_score,
            verdict=verdict,
            recommended_action=action,
            contributions=contributions,
        )


def analyze_voice_turn(frames: Sequence[AcousticFrame], turn_id: str = "turn-0") -> AcousticSpoofReport:
    """Convenience wrapper to score a sequence of AcousticFrames."""
    return VoiceSpoofAnalyzer().analyze(frames, turn_id=turn_id)
