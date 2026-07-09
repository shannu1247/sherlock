"""
Unit Tests for Sherlock Candidate Identifier

Tests all three signal analyzers and the fusion engine
across simple and edge-case scenarios.
"""

import sys
import os
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from datetime import datetime, timedelta
import pytest

from models.data_models import (
    EventType, ExternalMetadata, MeetingEvent,
    MeetingState, Participant, TranscriptEntry,
)
from signals.name_signal import NameSignal
from signals.behavior_signal import BehaviorSignal
from signals.transcript_signal import TranscriptSignal
from engine.fusion_engine import FusionEngine
from simulator.simulator import MeetingSimulator


# ── Helpers ──────────────────────────────────────────────────────────────

def make_state(
    candidate_name=None,
    candidate_email=None,
    interviewer_names=None,
    participants=None,
    transcript=None,
) -> MeetingState:
    state = MeetingState()
    state.metadata = ExternalMetadata(
        candidate_name=candidate_name,
        candidate_email=candidate_email,
        interviewer_names=interviewer_names or [],
    )
    if participants:
        for p in participants:
            state.participants[p.id] = p
    if transcript:
        state.transcript = transcript
    return state


def make_participant(pid, name, email=None, webcam=True, speaking_sec=0) -> Participant:
    p = Participant(id=pid, display_name=name, email=email)
    p.is_webcam_on = webcam
    p.total_speaking_duration_sec = speaking_sec
    p.speaking_segments = 1 if speaking_sec > 0 else 0
    return p


def make_transcript(pid, speaker, texts) -> list[TranscriptEntry]:
    t = datetime(2024, 1, 1, 10, 0, 0)
    entries = []
    for i, text in enumerate(texts):
        entries.append(TranscriptEntry(
            timestamp=t + timedelta(minutes=i),
            participant_id=pid,
            speaker_name=speaker,
            text=text,
        ))
    return entries


# ── Name Signal Tests ─────────────────────────────────────────────────────

class TestNameSignal:
    def setup_method(self):
        self.ns = NameSignal()

    def test_exact_name_match_scores_high(self):
        state = make_state(
            candidate_name="John Smith",
            participants=[make_participant("p1", "John Smith")],
        )
        scores = self.ns.analyze(state)
        assert len(scores) == 1
        assert scores[0].score > 0.75, "Exact name match should score > 75%"

    def test_interviewer_name_scores_low(self):
        state = make_state(
            candidate_name="Alice Wang",
            interviewer_names=["Bob Jones"],
            participants=[
                make_participant("p1", "Bob Jones"),
                make_participant("p2", "Alice Wang"),
            ],
        )
        scores = {s.participant_id: s for s in self.ns.analyze(state)}
        assert scores["p1"].score < 0.3, "Known interviewer should score low"
        assert scores["p2"].score > 0.7, "Candidate name match should score high"

    def test_device_name_recognized(self):
        state = make_state(
            candidate_name="Jane Doe",
            participants=[make_participant("p1", "MacBook Pro")],
        )
        scores = self.ns.analyze(state)
        assert scores[0].sub_signals.get("is_device_name") == 1.0

    def test_nickname_matching(self):
        state = make_state(
            candidate_name="Michael Johnson",
            participants=[make_participant("p1", "Mike J")],
        )
        scores = self.ns.analyze(state)
        # Fuzzy + nickname should give a moderate-to-high score
        assert scores[0].score > 0.4

    def test_email_match_scores_very_high(self):
        state = make_state(
            candidate_email="jane.doe@gmail.com",
            participants=[make_participant("p1", "Jane", email="jane.doe@gmail.com")],
        )
        scores = self.ns.analyze(state)
        assert scores[0].score > 0.85, "Email match should score very high"

    def test_no_metadata_returns_neutral(self):
        state = make_state(
            participants=[make_participant("p1", "Random Person")],
        )
        scores = self.ns.analyze(state)
        # With no metadata, score should be near neutral
        assert 0.25 <= scores[0].score <= 0.65

    def test_email_name_extraction(self):
        ns = NameSignal()
        assert ns._extract_name_from_email("john.doe@example.com") == "John Doe"
        assert ns._extract_name_from_email("janesmithwork@gmail.com") == "Janesmithwork"  # single token > 2 chars → returns capitalized
        assert ns._extract_name_from_email("a.b@x.com") == "A B"

    def test_fuzzy_name_match_scores(self):
        ns = NameSignal()
        assert ns._fuzzy_name_match("John Smith", "John Smith") == 1.0
        assert ns._fuzzy_name_match("Jon Smith", "John Smith") > 0.7
        assert ns._fuzzy_name_match("Alice", "Bob") < 0.4
        assert ns._fuzzy_name_match("", "Bob") == 0.0

    def test_is_device_name(self):
        ns = NameSignal()
        assert ns._is_device_name("MacBook Pro") is True
        assert ns._is_device_name("iPhone 14") is True
        assert ns._is_device_name("Guest 3") is True
        assert ns._is_device_name("Sarah Johnson") is False
        assert ns._is_device_name("Raj Patel") is False


# ── Behavior Signal Tests ─────────────────────────────────────────────────

class TestBehaviorSignal:
    def setup_method(self):
        self.bs = BehaviorSignal()

    def test_webcam_on_scores_higher(self):
        state = make_state(
            participants=[
                make_participant("p1", "Alice", webcam=True),
                make_participant("p2", "Bob", webcam=False),
            ],
        )
        scores = {s.participant_id: s for s in self.bs.analyze(state)}
        assert scores["p1"].sub_signals["webcam"] > scores["p2"].sub_signals["webcam"]

    def test_silent_participant_scores_low(self):
        state = make_state(
            participants=[
                make_participant("p1", "Interviewer", speaking_sec=60),
                make_participant("p2", "Candidate", speaking_sec=90),
                make_participant("p3", "Silent Observer", speaking_sec=0),
            ],
        )
        scores = {s.participant_id: s for s in self.bs.analyze(state)}
        assert scores["p3"].sub_signals["speaking_pattern"] <= 0.2

    def test_elimination_works(self):
        state = make_state(
            interviewer_names=["Alex Interviewer"],
            participants=[
                make_participant("p1", "Alex Interviewer"),
                make_participant("p2", "Unknown Candidate"),
            ],
        )
        scores = {s.participant_id: s for s in self.bs.analyze(state)}
        # The non-interviewer should get a high elimination score
        assert scores["p2"].sub_signals["elimination"] > 0.7
        assert scores["p1"].sub_signals["elimination"] < 0.3


# ── Transcript Signal Tests ───────────────────────────────────────────────

class TestTranscriptSignal:
    def setup_method(self):
        self.ts = TranscriptSignal()

    def test_candidate_phrases_score_high(self):
        state = make_state(
            candidate_name="Alice",
            participants=[
                make_participant("p1", "Alice"),
                make_participant("p2", "Bob"),
            ],
            transcript=[
                *make_transcript("p1", "Alice", [
                    "I applied for the software engineering role.",
                    "In my previous role, I built a distributed caching system.",
                    "I'm currently working on my ML thesis at university.",
                ]),
                *make_transcript("p2", "Bob", [
                    "Tell me about yourself and your experience.",
                    "Can you walk me through your most challenging project?",
                    "How would you design a scalable notification system?",
                ]),
            ],
        )
        scores = {s.participant_id: s for s in self.ts.analyze(state)}
        assert scores["p1"].score > scores["p2"].score, \
            "Candidate should score higher than interviewer"

    def test_interviewer_phrases_score_low_for_candidate(self):
        state = make_state(
            participants=[make_participant("p1", "Interviewer")],
            transcript=make_transcript("p1", "Interviewer", [
                "Tell me about yourself.",
                "What are your strengths and weaknesses?",
                "Why did you apply for this position?",
                "How would you approach this system design problem?",
            ]),
        )
        scores = self.ts.analyze(state)
        assert scores[0].sub_signals["cue_ratio"] < 0.4

    def test_no_transcript_returns_neutral(self):
        state = make_state(
            participants=[make_participant("p1", "Alice")],
        )
        scores = self.ts.analyze(state)
        assert scores[0].score == 0.5

    def test_self_intro_name_match(self):
        state = make_state(
            candidate_name="Priya Sharma",
            participants=[make_participant("p1", "Priya Sharma")],
            transcript=make_transcript("p1", "Priya Sharma", [
                "Hi! I'm Priya. I applied for the ML engineer role and I'm excited to be here."
            ]),
        )
        scores = self.ts.analyze(state)
        assert scores[0].sub_signals.get("self_intro", 0) > 0.7


# ── Fusion Engine Tests ───────────────────────────────────────────────────

class TestFusionEngine:
    def setup_method(self):
        self.engine = FusionEngine()

    def test_single_participant_identified(self):
        state = make_state(
            candidate_name="Alice Green",
            participants=[make_participant("p1", "Alice Green")],
        )
        verdicts = self.engine.analyze(state)
        assert len(verdicts) == 1
        assert verdicts[0].is_predicted_candidate is True

    def test_candidate_ranked_first(self):
        state = make_state(
            candidate_name="Priya Sharma",
            interviewer_names=["Alex Chen"],
            participants=[
                make_participant("p1", "Alex Chen", webcam=True, speaking_sec=30),
                make_participant("p2", "Priya Sharma", webcam=True, speaking_sec=80),
            ],
        )
        verdicts = self.engine.analyze(state)
        # Candidate should be ranked first (highest confidence)
        assert verdicts[0].display_name == "Priya Sharma"
        assert verdicts[0].is_predicted_candidate is True
        assert verdicts[0].confidence > verdicts[1].confidence

    def test_explanation_generated(self):
        state = make_state(
            candidate_name="Bob Lee",
            participants=[make_participant("p1", "Bob Lee")],
        )
        verdicts = self.engine.analyze(state)
        assert len(verdicts[0].explanation) > 0
        assert "Bob Lee" in verdicts[0].explanation

    def test_signal_breakdown_present(self):
        state = make_state(
            candidate_name="Carol King",
            participants=[make_participant("p1", "Carol King")],
        )
        verdicts = self.engine.analyze(state)
        assert len(verdicts[0].signal_breakdown) == 4  # name, behavior, transcript, llm
        signal_names = {s.signal_name for s in verdicts[0].signal_breakdown}
        assert "name_match" in signal_names
        assert "behavior" in signal_names
        assert "transcript" in signal_names
        assert "llm_analysis" in signal_names

    def test_empty_meeting_returns_empty(self):
        state = make_state()
        verdicts = self.engine.analyze(state)
        assert verdicts == []

    def test_no_crash_with_missing_signals(self):
        """Engine should not crash even if a signal analyzer fails internally."""
        state = make_state(
            participants=[make_participant("p1", "Test User")],
        )
        try:
            verdicts = self.engine.analyze(state)
            assert len(verdicts) >= 0  # just shouldn't crash
        except Exception as e:
            pytest.fail(f"FusionEngine crashed: {e}")


# ── Full Scenario Integration Tests ──────────────────────────────────────

class TestScenarioIntegration:
    def setup_method(self):
        self.sim = MeetingSimulator()
        self.engine = FusionEngine()

    def _run_scenario(self, scenario_id: int):
        state = self.sim.create_meeting_state(scenario_id)
        state = self.sim.play_events(state, scenario_id)
        return self.engine.analyze(state)

    def test_scenario_0_normal_interview(self):
        verdicts = self._run_scenario(0)
        predicted = next((v for v in verdicts if v.is_predicted_candidate), None)
        assert predicted is not None
        assert "Priya" in predicted.display_name
        assert predicted.confidence > 0.6

    def test_scenario_1_nickname_candidate(self):
        verdicts = self._run_scenario(1)
        predicted = next((v for v in verdicts if v.is_predicted_candidate), None)
        assert predicted is not None
        # Mike J is the candidate (Michael Johnson)
        assert "Mike" in predicted.display_name or "Michael" in predicted.display_name

    def test_scenario_2_device_name(self):
        verdicts = self._run_scenario(2)
        predicted = next((v for v in verdicts if v.is_predicted_candidate), None)
        assert predicted is not None
        # Aisha joined as MacBook Pro, then changed to Aisha P
        assert "Aisha" in predicted.display_name or predicted.confidence > 0.5

    def test_scenario_3_wrong_metadata(self):
        verdicts = self._run_scenario(3)
        predicted = next((v for v in verdicts if v.is_predicted_candidate), None)
        assert predicted is not None
        # Lisa Chen is the real candidate despite wrong name in metadata
        assert "Lisa" in predicted.display_name

    def test_scenario_4_multi_interviewer(self):
        verdicts = self._run_scenario(4)
        predicted = next((v for v in verdicts if v.is_predicted_candidate), None)
        assert predicted is not None
        assert "Raj" in predicted.display_name

    def test_scenario_5_name_change(self):
        verdicts = self._run_scenario(5)
        predicted = next((v for v in verdicts if v.is_predicted_candidate), None)
        assert predicted is not None
        # Jessica Lee changed from jlee_laptop
        assert "Jessica" in predicted.display_name or "jlee" in predicted.display_name.lower()

    def test_all_scenarios_find_a_candidate(self):
        """All 6 scenarios must identify someone as the candidate."""
        for scenario_id in range(6):
            verdicts = self._run_scenario(scenario_id)
            predicted = next((v for v in verdicts if v.is_predicted_candidate), None)
            assert predicted is not None, \
                f"Scenario {scenario_id} failed to identify any candidate"


if __name__ == "__main__":
    # Run with: python tests/test_signals.py
    import pytest
    pytest.main([__file__, "-v", "--tb=short"])
