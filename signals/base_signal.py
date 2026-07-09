"""
Sherlock Signal Analyzers — Base Class

Every signal analyzer inherits from BaseSignal and implements the
`analyze()` method, which inspects the current meeting state and
returns a list of SignalScore objects (one per participant).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from models.data_models import MeetingState, SignalScore


class BaseSignal(ABC):
    """
    Abstract base class for all signal analyzers.
    
    Each analyzer examines one dimension of evidence
    (names, behavior, transcript, etc.) and produces
    a score per participant indicating how likely they
    are to be the interview candidate.
    """

    name: str = "base_signal"
    weight: float = 0.5  # default weight in fusion

    @abstractmethod
    def analyze(self, state: MeetingState) -> list[SignalScore]:
        """
        Analyze the current meeting state and return scores.

        Args:
            state: The current MeetingState snapshot.

        Returns:
            A list of SignalScore, one per participant,
            with score in [0, 1] and a reasoning string.
        """
        ...

    def _make_score(
        self,
        participant_id: str,
        score: float,
        reasoning: str,
        sub_signals: dict[str, float] | None = None,
    ) -> SignalScore:
        """Helper to construct a SignalScore with this analyzer's metadata."""
        return SignalScore(
            signal_name=self.name,
            participant_id=participant_id,
            score=max(0.0, min(1.0, score)),
            weight=self.weight,
            reasoning=reasoning,
            sub_signals=sub_signals or {},
        )
