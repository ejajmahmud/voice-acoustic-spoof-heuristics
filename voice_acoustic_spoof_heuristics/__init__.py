"""Voice Acoustic Spoof Heuristics: deepfake & ultrasonic injection risk scorer."""
from .core import (
    AcousticFrame,
    AcousticSpoofReport,
    AcousticValidationError,
    FeatureContribution,
    SpoofVerdict,
    VoiceSpoofAnalyzer,
    analyze_voice_turn,
)

__version__ = "0.1.0"
__all__ = [
    "AcousticFrame",
    "AcousticSpoofReport",
    "AcousticValidationError",
    "FeatureContribution",
    "SpoofVerdict",
    "VoiceSpoofAnalyzer",
    "analyze_voice_turn",
]
