"""Anomaly detection strategies for fabric inspection."""

from app.detectors.anomaly_detector import IAnomalyDetector
from app.detectors.patchcore_detector import PatchcoreDetector
from app.detectors.winclip_detector import WinClipDetector

__all__ = ["IAnomalyDetector", "PatchcoreDetector", "WinClipDetector"]
