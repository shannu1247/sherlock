"""
Sherlock — Behavior Signal Analyzer

Analyzes participant behavior patterns to identify the candidate.
Candidates exhibit distinct behavioral signatures compared to
interviewers and observers:

Signals:
  - Join order & timing (candidates join on time or slightly early)
  - Webcam usage (candidates almost always turn webcam on)
  - Speaking patterns (candidates respond more, initiate less)
  - Speaking duration distribution (candidates speak ~40-60% in 1:1)
  - Screen sharing (candidates share screen in technical interviews)
  - Participant count reasoning (elimination logic)
"""

from __future__ import annotations

from datetime import timedelta

from models.data_models import MeetingState, SignalScore, EventType
from signals.base_signal import BaseSignal


class BehaviorSignal(BaseSignal):
    """
    Analyzes behavioral patterns to score candidate likelihood.
    """

    name = "behavior"
    weight = 0.30

    def analyze(self, state: MeetingState) -> list[SignalScore]:
        scores: list[SignalScore] = []
        n_participants = len(state.participants)

        if n_participants == 0:
            return scores

        # Precompute aggregate stats
        total_speaking = sum(
            p.total_speaking_duration_sec for p in state.participants.values()
        )
        join_times = {
            pid: p.join_time
            for pid, p in state.participants.items()
            if p.join_time is not None
        }
        # Sort by join order
        join_order = sorted(join_times.items(), key=lambda x: x[1])
        join_rank = {pid: i for i, (pid, _) in enumerate(join_order)}

        for pid, participant in state.participants.items():
            sub_signals: dict[str, float] = {}
            reasons: list[str] = []

            # ── 1. Join Timing Score ─────────────────────────────────
            join_score = self._score_join_timing(
                state, pid, join_rank, n_participants
            )
            sub_signals["join_timing"] = join_score
            if join_score > 0.6:
                rank = join_rank.get(pid, -1)
                reasons.append(
                    f"Joined {'first' if rank == 0 else f'#{rank+1}'} — "
                    f"consistent with candidate pattern"
                )

            # ── 2. Webcam Score ──────────────────────────────────────
            webcam_score = self._score_webcam(state, pid, n_participants)
            sub_signals["webcam"] = webcam_score
            if participant.is_webcam_on:
                reasons.append("Webcam is ON (candidates typically have webcam on)")
            elif n_participants > 1:
                # Check if they're the only one WITHOUT webcam
                others_on = sum(
                    1 for p in state.participants.values()
                    if p.id != pid and p.is_webcam_on
                )
                if others_on == n_participants - 1:
                    reasons.append("Only participant with webcam OFF")

            # ── 3. Speaking Pattern Score ─────────────────────────────
            speaking_score = self._score_speaking(
                state, pid, total_speaking, n_participants
            )
            sub_signals["speaking_pattern"] = speaking_score
            if participant.total_speaking_duration_sec > 0:
                pct = (
                    participant.total_speaking_duration_sec / total_speaking * 100
                    if total_speaking > 0
                    else 0
                )
                reasons.append(
                    f"Speaking {pct:.0f}% of total talk time "
                    f"({participant.speaking_segments} segments)"
                )
            else:
                reasons.append("Has not spoken yet")

            # ── 4. Screen Share Score ────────────────────────────────
            screen_score = self._score_screen_share(state, pid)
            sub_signals["screen_share"] = screen_score
            if participant.is_screen_sharing:
                reasons.append("Currently sharing screen (common for candidates)")

            # ── 5. Elimination Score ─────────────────────────────────
            elimination_score = self._score_elimination(state, pid)
            sub_signals["elimination"] = elimination_score
            if elimination_score > 0.7:
                reasons.append(
                    "Only unidentified participant remaining after eliminating "
                    "known interviewers/observers"
                )

            # ── 6. Participant Left Check ────────────────────────────
            if participant.leave_time is not None:
                sub_signals["left_meeting"] = 0.2
                reasons.append("Has left the meeting (unusual for candidate)")

            # ── Combine ──────────────────────────────────────────────
            final_score = self._combine_behavior_scores(sub_signals)

            if not reasons:
                reasons.append("Insufficient behavioral data")

            scores.append(
                self._make_score(
                    participant_id=pid,
                    score=final_score,
                    reasoning="; ".join(reasons),
                    sub_signals=sub_signals,
                )
            )

        return scores

    # ── Scoring helpers ──────────────────────────────────────────────────

    def _score_join_timing(
        self,
        state: MeetingState,
        pid: str,
        join_rank: dict[str, int],
        n_participants: int,
    ) -> float:
        """
        Candidates typically join around the scheduled time.
        In a 1:1 or small meeting, the second joiner is often the candidate
        (interviewer sets up first). In larger meetings, order is less meaningful.
        """
        participant = state.participants[pid]
        rank = join_rank.get(pid, -1)

        if rank == -1 or participant.join_time is None:
            return 0.5  # neutral

        # Check timing relative to scheduled time
        if state.metadata.scheduled_time and participant.join_time:
            diff = (participant.join_time - state.metadata.scheduled_time).total_seconds()
            # Candidates typically join -5 to +5 minutes of scheduled time
            if -300 <= diff <= 300:
                timing_bonus = 0.7
            elif -600 <= diff <= 600:
                timing_bonus = 0.5
            else:
                timing_bonus = 0.3  # very early/late is less typical for candidate
        else:
            timing_bonus = 0.5  # no scheduled time available

        # In small meetings (2-3 people), being the 2nd joiner is a signal
        if n_participants <= 3:
            if rank == 1:  # second to join
                return max(timing_bonus, 0.65)
            elif rank == 0:  # first to join (often the interviewer)
                return min(timing_bonus, 0.45)
        
        # In larger meetings, join order is less meaningful
        return timing_bonus * 0.8

    def _score_webcam(
        self, state: MeetingState, pid: str, n_participants: int
    ) -> float:
        """
        Candidates almost always have webcam on for interviews.
        Observers often join with webcam off.
        """
        participant = state.participants[pid]

        if participant.is_webcam_on:
            # Count how many have webcam on
            n_webcam_on = sum(
                1 for p in state.participants.values() if p.is_webcam_on
            )
            if n_webcam_on <= 2:
                return 0.7  # one of few with webcam on
            return 0.6  # webcam on but many others too
        else:
            # Webcam off: slight negative signal
            n_webcam_off = sum(
                1 for p in state.participants.values() if not p.is_webcam_on
            )
            if n_webcam_off == 1:
                return 0.25  # only one with webcam off — less likely candidate
            return 0.4  # some others also have webcam off

    def _score_speaking(
        self,
        state: MeetingState,
        pid: str,
        total_speaking: float,
        n_participants: int,
    ) -> float:
        """
        In an interview, the candidate typically speaks 30-60% of the time
        (less than interviewer in behavioral, more in technical).
        Silent participants are likely observers.
        """
        participant = state.participants[pid]

        if total_speaking == 0:
            return 0.5  # no data yet

        if participant.total_speaking_duration_sec == 0:
            return 0.2  # never spoken → likely observer

        ratio = participant.total_speaking_duration_sec / total_speaking

        # In 1:1, candidate speaks ~40-60%
        if n_participants == 2:
            if 0.25 <= ratio <= 0.65:
                return 0.7
            elif ratio > 0.65:
                return 0.5  # talks too much — might be interviewer
            else:
                return 0.4

        # In multi-participant, candidate usually speaks 2nd most
        if n_participants >= 3:
            # Rank participants by speaking time
            speaking_ranked = sorted(
                state.participants.values(),
                key=lambda p: p.total_speaking_duration_sec,
                reverse=True,
            )
            speak_rank = next(
                (i for i, p in enumerate(speaking_ranked) if p.id == pid), -1
            )
            if speak_rank == 1:  # 2nd most talkative
                return 0.7
            elif speak_rank == 0:  # most talkative (often interviewer)
                return 0.45
            elif ratio < 0.05:  # barely speaks
                return 0.15
            return 0.4

        return 0.5

    def _score_screen_share(self, state: MeetingState, pid: str) -> float:
        """
        In coding interviews, the candidate typically shares their screen.
        This is a moderately strong signal.
        """
        participant = state.participants[pid]
        if participant.is_screen_sharing:
            # Check if multiple people are sharing (unusual)
            n_sharing = sum(
                1 for p in state.participants.values() if p.is_screen_sharing
            )
            if n_sharing == 1:
                return 0.75  # only one sharing → strong candidate signal
            return 0.55  # multiple sharing → less definitive

        # Not sharing: weak negative (many interviews don't involve screen share)
        return 0.45

    def _score_elimination(self, state: MeetingState, pid: str) -> float:
        """
        If we know all interviewers, anyone NOT matching them is more
        likely to be the candidate. This is a powerful elimination signal.
        """
        meta = state.metadata
        if not meta.interviewer_names:
            return 0.5  # can't eliminate without interviewer names

        from signals.name_signal import NameSignal
        ns = NameSignal()

        participant = state.participants[pid]

        # Check if this participant matches any interviewer
        max_interviewer_match = 0.0
        for iname in meta.interviewer_names:
            match = ns._fuzzy_name_match(participant.display_name, iname)
            max_interviewer_match = max(max_interviewer_match, match)

        if max_interviewer_match > 0.7:
            return 0.15  # matches an interviewer → not the candidate

        # Count how many participants DON'T match any interviewer
        non_interviewers = []
        for other_pid, other in state.participants.items():
            best_match = 0.0
            for iname in meta.interviewer_names:
                m = ns._fuzzy_name_match(other.display_name, iname)
                best_match = max(best_match, m)
            if best_match < 0.5:
                non_interviewers.append(other_pid)

        if len(non_interviewers) == 1 and pid in non_interviewers:
            return 0.85  # only one non-interviewer → very likely the candidate

        if pid in non_interviewers:
            return 0.6  # one of several non-interviewers

        return 0.3

    def _combine_behavior_scores(self, sub_signals: dict[str, float]) -> float:
        """Weighted combination of all behavior sub-signals."""
        weights = {
            "join_timing": 0.15,
            "webcam": 0.20,
            "speaking_pattern": 0.25,
            "screen_share": 0.10,
            "elimination": 0.25,
            "left_meeting": 0.05,
        }

        total_weight = 0.0
        total_score = 0.0

        for key, weight in weights.items():
            if key in sub_signals:
                total_score += sub_signals[key] * weight
                total_weight += weight

        if total_weight == 0:
            return 0.5

        return total_score / total_weight
