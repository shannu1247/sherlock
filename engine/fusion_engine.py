"""
Sherlock — Confidence Fusion Engine

Combines multiple signal scores using a Bayesian-inspired weighted
fusion approach to produce a final per-participant confidence score
and a natural language explanation.

Key features:
  - Weighted combination with dynamic weight adjustment
  - Confidence calibration (avoid false certainty)
  - Natural language explanation generation
  - Audit trail of all signal contributions
  - Handles edge cases (single participant, no signals, ties)
"""

from __future__ import annotations

from models.data_models import (
    MeetingState,
    SignalScore,
    CandidateVerdict,
)
from signals.base_signal import BaseSignal
from signals.name_signal import NameSignal
from signals.behavior_signal import BehaviorSignal
from signals.transcript_signal import TranscriptSignal
from signals.llm_transcript_signal import LLMTranscriptSignal


class FusionEngine:
    """
    The core intelligence engine that fuses multiple signal analyzer
    outputs into a unified candidate prediction with confidence scores.
    """

    def __init__(self):
        self.analyzers: list[BaseSignal] = [
            NameSignal(),
            BehaviorSignal(),
            TranscriptSignal(),
            LLMTranscriptSignal(),
        ]

    def analyze(self, state: MeetingState) -> list[CandidateVerdict]:
        """
        Run all signal analyzers and fuse their outputs into verdicts.

        Returns:
            List of CandidateVerdict, one per participant, sorted by
            confidence (highest first). The top one has
            is_predicted_candidate=True if confidence > threshold.
        """
        if not state.participants:
            return []

        # ── 1. Collect all signals ───────────────────────────────────
        all_signals: dict[str, list[SignalScore]] = {
            pid: [] for pid in state.participants
        }

        for analyzer in self.analyzers:
            try:
                scores = analyzer.analyze(state)
                for score in scores:
                    if score.participant_id in all_signals:
                        all_signals[score.participant_id].append(score)
            except Exception as e:
                # Don't let one analyzer crash the whole system
                print(f"[WARN] Analyzer {analyzer.name} failed: {e}")
                continue

        # ── 2. Fuse signals per participant ──────────────────────────
        verdicts: list[CandidateVerdict] = []

        for pid, signals in all_signals.items():
            participant = state.participants[pid]
            confidence = self._fuse_scores(signals)
            explanation = self._generate_explanation(
                participant.display_name, signals, confidence
            )

            verdicts.append(
                CandidateVerdict(
                    participant_id=pid,
                    display_name=participant.display_name,
                    confidence=confidence,
                    signal_breakdown=signals,
                    explanation=explanation,
                )
            )

        # ── 3. Normalize & select candidate ──────────────────────────
        verdicts = self._normalize_verdicts(verdicts)
        verdicts.sort(key=lambda v: v.confidence, reverse=True)

        # Mark the top candidate
        if verdicts:
            top = verdicts[0]
            # Only mark as candidate if confidence is meaningfully above others
            if len(verdicts) == 1:
                top.is_predicted_candidate = True
            elif top.confidence > 0.35:
                gap = top.confidence - verdicts[1].confidence
                if gap > 0.05 or top.confidence > 0.6:
                    top.is_predicted_candidate = True

        # Store verdicts in state
        state.verdicts = verdicts

        return verdicts

    def _fuse_scores(self, signals: list[SignalScore]) -> float:
        """
        Fuse multiple signal scores using weighted average.

        This is a Bayesian-inspired approach where each signal acts as
        an independent piece of evidence updating our belief about
        whether this participant is the candidate.
        """
        if not signals:
            return 0.5  # no evidence → maximum uncertainty

        total_weight = 0.0
        weighted_sum = 0.0

        for signal in signals:
            w = signal.weight
            weighted_sum += signal.score * w
            total_weight += w

        if total_weight == 0:
            return 0.5

        raw_score = weighted_sum / total_weight

        # Apply confidence calibration
        # Pull extreme scores slightly toward center to avoid overconfidence
        calibrated = self._calibrate(raw_score, len(signals))

        return round(calibrated, 4)

    def _calibrate(self, score: float, n_signals: int) -> float:
        """
        Calibrate the score to prevent overconfidence.
        
        With few signals, we should be less certain.
        With many agreeing signals, we can be more confident.
        """
        # Certainty factor: increases with number of signals
        certainty = min(1.0, n_signals / 3.0)  # max certainty at 3+ signals

        # Pull toward 0.5 based on uncertainty
        center = 0.5
        calibrated = center + (score - center) * certainty

        # Clamp
        return max(0.01, min(0.99, calibrated))

    def _normalize_verdicts(
        self, verdicts: list[CandidateVerdict]
    ) -> list[CandidateVerdict]:
        """
        Normalize confidence scores to increase contrast while preserving
        meaningful differences between easy and hard scenarios.
        
        Uses a soft normalization that amplifies existing differences
        rather than stretching everything to the same [0.1, 0.9] range.
        """
        if len(verdicts) <= 1:
            return verdicts

        # Find the range of scores
        scores = [v.confidence for v in verdicts]
        max_score = max(scores)
        min_score = min(scores)
        spread = max_score - min_score

        if spread < 0.03:
            # All very similar — can't distinguish, set all to ~0.5
            for v in verdicts:
                v.confidence = 0.5
            return verdicts

        # Soft normalization: amplify differences without forcing to fixed range.
        # This preserves the distinction between easy (clear) and hard (ambiguous)
        # scenarios by scaling based on actual evidence strength.
        amplification = min(2.0, 0.3 / spread)  # stronger amp for tighter spreads
        center = sum(scores) / len(scores)

        for v in verdicts:
            # Push scores away from the center proportionally
            delta = (v.confidence - center) * amplification
            v.confidence = round(max(0.05, min(0.98, center + delta)), 4)

        return verdicts

    def _generate_explanation(
        self,
        display_name: str,
        signals: list[SignalScore],
        confidence: float,
    ) -> str:
        """
        Generate a human-readable explanation for why this participant
        was scored the way they were.
        """
        lines: list[str] = []

        # Overall assessment
        if confidence > 0.75:
            lines.append(
                f"🟢 HIGH CONFIDENCE: '{display_name}' is very likely the candidate."
            )
        elif confidence > 0.55:
            lines.append(
                f"🟡 MODERATE CONFIDENCE: '{display_name}' may be the candidate."
            )
        elif confidence > 0.35:
            lines.append(
                f"🟠 LOW CONFIDENCE: '{display_name}' shows weak candidate signals."
            )
        else:
            lines.append(
                f"🔴 UNLIKELY: '{display_name}' is probably NOT the candidate."
            )

        # Signal-by-signal breakdown
        lines.append("\nEvidence breakdown:")
        for signal in sorted(signals, key=lambda s: s.score, reverse=True):
            icon = "✅" if signal.score > 0.6 else "⚠️" if signal.score > 0.4 else "❌"
            lines.append(
                f"  {icon} {signal.signal_name}: {signal.score:.0%} — {signal.reasoning}"
            )

        return "\n".join(lines)
