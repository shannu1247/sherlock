"""
Sherlock — Transcript Signal Analyzer

Analyzes the speaker-attributed transcript to identify the candidate
using natural language cues. Works WITHOUT any external API — uses
keyword/pattern-based heuristics (with optional LLM upgrade path).

Signals detected:
  - Self-introductions ("Hi, I'm John, I applied for...")
  - Interviewer phrases ("Tell me about yourself", "Let's start")
  - Candidate responses (describing experience, projects, skills)
  - Role-revealing cues ("When I was at [company]...", "In my project...")
  - Question asymmetry (interviewers ask more questions)
"""

from __future__ import annotations

import re
from collections import defaultdict

from models.data_models import MeetingState, SignalScore
from signals.base_signal import BaseSignal


# ── Keyword patterns ────────────────────────────────────────────────────

# Phrases that strongly suggest the speaker IS an interviewer
INTERVIEWER_PHRASES = [
    r"(?i)tell me about yourself",
    r"(?i)walk me through your",
    r"(?i)can you (explain|describe|tell)",
    r"(?i)why (did you|do you|are you|should we)",
    r"(?i)what (made you|draws you|interests you|attracted you)",
    r"(?i)let me introduce (myself|the team|the company|the role)",
    r"(?i)i('m|am) (the|a|your) (interviewer|hiring manager|recruiter|team lead)",
    r"(?i)we('re| are) (looking for|hiring|interviewing|building)",
    r"(?i)how would you (approach|handle|solve|design|deal with)",
    r"(?i)have you (ever|worked with|used|built|experienced)",
    r"(?i)what('s| is) your (experience|background|strength|weakness)",
    r"(?i)describe a (time|situation|project|challenge)",
    r"(?i)let('s| us) (start|begin|get started|move on|jump into)",
    r"(?i)do you have any questions (for us|for me|about)",
    r"(?i)thanks for (joining|coming|taking the time|applying)",
    r"(?i)we('ll| will) (get back to you|let you know|be in touch)",
    r"(?i)the (role|position|job) (involves|requires|is about)",
    r"(?i)i('ll| will) be (interviewing|evaluating|assessing)",
]

# Phrases that strongly suggest the speaker IS the candidate
CANDIDATE_PHRASES = [
    r"(?i)i (applied|am applying|submitted my) (for|to|application)",
    r"(?i)i('m|am) (a|an) (student|graduate|developer|engineer|designer)",
    r"(?i)i('m|am) (currently|presently) (working|studying|pursuing)",
    r"(?i)in my (previous|last|current|recent) (role|job|position|project|internship)",
    r"(?i)i (built|developed|created|designed|implemented|worked on) (a|an|the)",
    r"(?i)my (experience|background|expertise|skills|portfolio|resume|cv)",
    r"(?i)i (graduated|studied|majored|completed) (from|in|at)",
    r"(?i)i('m|am) (excited|thrilled|interested|passionate) (about|to)",
    r"(?i)thank you for (having|interviewing|considering|this opportunity)",
    r"(?i)i (noticed|saw|read about|found) (the|this|your) (job|role|position|posting)",
    r"(?i)i('d| would) (love|like) to (join|work|contribute|be part of)",
    r"(?i)when i was (at|with|working for|interning at)",
    r"(?i)i (have|had) (\d+) (years|months) (of experience|experience)",
    r"(?i)my (github|portfolio|linkedin|website|resume)",
    r"(?i)i (prepared|practiced|researched|looked into)",
]

# Question-asking patterns (interviewers ask more questions)
QUESTION_PATTERNS = [
    r"\?$",
    r"(?i)^(what|how|why|when|where|who|can|could|would|do|does|is|are|have|has)\b",
]


class TranscriptSignal(BaseSignal):
    """
    Analyzes transcript content to identify candidate vs interviewer
    based on linguistic patterns.
    """

    name = "transcript"
    weight = 0.35  # transcript is highly informative

    def analyze(self, state: MeetingState) -> list[SignalScore]:
        scores: list[SignalScore] = []
        transcript = state.transcript

        if not transcript:
            # No transcript yet — return neutral scores
            for pid in state.participants:
                scores.append(
                    self._make_score(
                        participant_id=pid,
                        score=0.5,
                        reasoning="No transcript data available yet",
                    )
                )
            return scores

        # ── Aggregate per-participant stats ──────────────────────────
        participant_stats: dict[str, dict] = defaultdict(
            lambda: {
                "interviewer_cues": 0,
                "candidate_cues": 0,
                "questions_asked": 0,
                "total_utterances": 0,
                "total_words": 0,
                "self_intro_detected": False,
                "intro_name": None,
                "matched_phrases": [],
            }
        )

        for entry in transcript:
            pid = entry.participant_id
            text = entry.text.strip()
            stats = participant_stats[pid]
            stats["total_utterances"] += 1
            stats["total_words"] += len(text.split())

            # Check interviewer phrases
            for pattern in INTERVIEWER_PHRASES:
                if re.search(pattern, text):
                    stats["interviewer_cues"] += 1
                    stats["matched_phrases"].append(
                        f"[INTERVIEWER] '{text[:60]}...'" if len(text) > 60 else f"[INTERVIEWER] '{text}'"
                    )
                    break  # count max once per utterance

            # Check candidate phrases
            for pattern in CANDIDATE_PHRASES:
                if re.search(pattern, text):
                    stats["candidate_cues"] += 1
                    stats["matched_phrases"].append(
                        f"[CANDIDATE] '{text[:60]}...'" if len(text) > 60 else f"[CANDIDATE] '{text}'"
                    )
                    break

            # Check for questions
            for pattern in QUESTION_PATTERNS:
                if re.search(pattern, text):
                    stats["questions_asked"] += 1
                    break

            # Detect self-introduction with name
            intro_match = re.search(
                r"(?i)(i('m|am)|my name is|this is|i'm called)\s+(\w+)",
                text,
            )
            if intro_match and not stats["self_intro_detected"]:
                stats["self_intro_detected"] = True
                stats["intro_name"] = intro_match.group(3)

        # ── Score each participant ───────────────────────────────────
        for pid, participant in state.participants.items():
            stats = participant_stats[pid]
            sub_signals: dict[str, float] = {}
            reasons: list[str] = []

            # 1. Cue ratio score
            cue_score = self._score_cue_ratio(stats)
            sub_signals["cue_ratio"] = cue_score

            if stats["interviewer_cues"] > 0 or stats["candidate_cues"] > 0:
                reasons.append(
                    f"Detected {stats['candidate_cues']} candidate cues vs "
                    f"{stats['interviewer_cues']} interviewer cues"
                )

            # 2. Question asymmetry score
            question_score = self._score_question_asymmetry(
                stats, participant_stats, pid
            )
            sub_signals["question_asymmetry"] = question_score
            if stats["questions_asked"] > 0:
                reasons.append(f"Asked {stats['questions_asked']} questions")

            # 3. Self-introduction match
            intro_score = self._score_self_intro(stats, state)
            sub_signals["self_intro"] = intro_score
            if stats["self_intro_detected"]:
                reasons.append(
                    f"Self-introduced as '{stats['intro_name']}'"
                )

            # 4. Speaking volume (candidates usually respond with longer answers)
            volume_score = self._score_speaking_volume(stats, participant_stats, pid)
            sub_signals["speaking_volume"] = volume_score

            # 5. Response pattern (candidates give longer answers to questions)
            response_score = self._score_response_pattern(stats, participant_stats, pid)
            sub_signals["response_pattern"] = response_score

            if stats["total_utterances"] == 0:
                reasons.append("No speech in transcript — likely observer")

            # ── Combine ──────────────────────────────────────────────
            final_score = self._combine_transcript_scores(sub_signals)

            if not reasons:
                reasons.append("Insufficient transcript data for classification")

            # Add top matched phrases to reasoning
            if stats["matched_phrases"]:
                top_phrases = stats["matched_phrases"][:3]
                reasons.append(f"Key phrases: {'; '.join(top_phrases)}")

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

    def _score_cue_ratio(self, stats: dict) -> float:
        """
        Score based on ratio of candidate cues to interviewer cues.
        More candidate cues → higher score.
        """
        c = stats["candidate_cues"]
        i = stats["interviewer_cues"]

        if c == 0 and i == 0:
            return 0.5  # no cues → neutral

        total = c + i
        candidate_ratio = c / total

        # Transform to score: 100% candidate cues → 0.9, 0% → 0.1
        return 0.1 + candidate_ratio * 0.8

    def _score_question_asymmetry(
        self,
        stats: dict,
        all_stats: dict[str, dict],
        pid: str,
    ) -> float:
        """
        Interviewers ask more questions than candidates.
        If this participant asks proportionally fewer questions → more likely candidate.
        """
        if stats["total_utterances"] == 0:
            return 0.5

        my_q_ratio = stats["questions_asked"] / stats["total_utterances"]

        # Compare to others
        others_q_ratios = []
        for other_pid, other_stats in all_stats.items():
            if other_pid != pid and other_stats["total_utterances"] > 0:
                others_q_ratios.append(
                    other_stats["questions_asked"] / other_stats["total_utterances"]
                )

        if not others_q_ratios:
            return 0.5

        avg_other_q_ratio = sum(others_q_ratios) / len(others_q_ratios)

        # Candidate asks fewer questions than interviewers
        if my_q_ratio < avg_other_q_ratio:
            return 0.65  # asks fewer questions → slight candidate lean
        elif my_q_ratio > avg_other_q_ratio * 1.5:
            return 0.35  # asks a lot of questions → interviewer-like
        return 0.5

    def _score_self_intro(self, stats: dict, state: MeetingState) -> float:
        """
        If someone says "I'm [name]" and it matches the expected candidate,
        strong positive signal. If it matches an interviewer, negative.
        """
        if not stats["self_intro_detected"] or not stats["intro_name"]:
            return 0.5  # neutral

        intro_name = stats["intro_name"].lower()
        meta = state.metadata

        # Check against candidate name
        if meta.candidate_name:
            candidate_first = meta.candidate_name.split()[0].lower()
            if intro_name == candidate_first:
                return 0.9  # strong match

            # Check with fuzzy
            from rapidfuzz import fuzz
            sim = fuzz.ratio(intro_name, candidate_first) / 100
            if sim > 0.7:
                return 0.8

        # Check against interviewer names
        if meta.interviewer_names:
            for iname in meta.interviewer_names:
                i_first = iname.split()[0].lower()
                if intro_name == i_first:
                    return 0.15  # matches interviewer → not candidate

        return 0.55  # introduced themselves, but can't confirm identity

    def _score_speaking_volume(
        self,
        stats: dict,
        all_stats: dict[str, dict],
        pid: str,
    ) -> float:
        """
        Candidates typically give medium-length responses.
        Very short or no responses suggest observer.
        """
        if stats["total_words"] == 0:
            return 0.15  # silent → likely observer

        total_words_all = sum(s["total_words"] for s in all_stats.values())
        if total_words_all == 0:
            return 0.5

        my_ratio = stats["total_words"] / total_words_all

        # In a 1:1 interview, candidate typically speaks 30-60% of words
        n_speakers = sum(1 for s in all_stats.values() if s["total_words"] > 0)
        if n_speakers <= 2:
            if 0.2 <= my_ratio <= 0.65:
                return 0.65
            return 0.4

        # In multi-participant, speaking a moderate amount is a signal
        if my_ratio >= 0.15:
            return 0.6
        elif my_ratio >= 0.05:
            return 0.4
        return 0.2  # barely speaks → observer

    def _score_response_pattern(
        self,
        stats: dict,
        all_stats: dict[str, dict],
        pid: str,
    ) -> float:
        """
        Candidates give longer answers per utterance (detailed responses).
        Interviewers make shorter, directive statements.
        """
        if stats["total_utterances"] == 0:
            return 0.5

        avg_words = stats["total_words"] / stats["total_utterances"]

        # Candidates typically give detailed answers (15-50 words per turn)
        if 10 <= avg_words <= 60:
            return 0.65
        elif avg_words > 60:
            return 0.55  # very long — could be either
        elif avg_words < 5:
            return 0.3  # very short responses — less likely candidate
        return 0.5

    def _combine_transcript_scores(self, sub_signals: dict[str, float]) -> float:
        """Weighted combination of transcript sub-signals."""
        weights = {
            "cue_ratio": 0.30,
            "question_asymmetry": 0.15,
            "self_intro": 0.20,
            "speaking_volume": 0.15,
            "response_pattern": 0.20,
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
