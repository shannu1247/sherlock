# 📊 Evaluation — Sherlock Candidate Identifier

## How We Tested

### Automated Test Suite

**29 tests** across 5 test classes, covering unit tests for each signal analyzer, the fusion engine, and full end-to-end scenario integration tests.

```bash
$ python -m pytest tests/ -v
========================= test session starts =========================
tests/test_signals.py::TestNameSignal::test_exact_name_match_scores_high PASSED
tests/test_signals.py::TestNameSignal::test_interviewer_name_scores_low PASSED
tests/test_signals.py::TestNameSignal::test_device_name_recognized PASSED
tests/test_signals.py::TestNameSignal::test_nickname_matching PASSED
tests/test_signals.py::TestNameSignal::test_email_match_scores_very_high PASSED
tests/test_signals.py::TestNameSignal::test_no_metadata_returns_neutral PASSED
tests/test_signals.py::TestNameSignal::test_email_name_extraction PASSED
tests/test_signals.py::TestNameSignal::test_fuzzy_name_match_scores PASSED
tests/test_signals.py::TestNameSignal::test_is_device_name PASSED
tests/test_signals.py::TestBehaviorSignal::test_webcam_on_scores_higher PASSED
tests/test_signals.py::TestBehaviorSignal::test_silent_participant_scores_low PASSED
tests/test_signals.py::TestBehaviorSignal::test_elimination_works PASSED
tests/test_signals.py::TestTranscriptSignal::test_candidate_phrases_score_high PASSED
tests/test_signals.py::TestTranscriptSignal::test_interviewer_phrases_score_low_for_candidate PASSED
tests/test_signals.py::TestTranscriptSignal::test_no_transcript_returns_neutral PASSED
tests/test_signals.py::TestTranscriptSignal::test_self_intro_name_match PASSED
tests/test_signals.py::TestFusionEngine::test_single_participant_identified PASSED
tests/test_signals.py::TestFusionEngine::test_candidate_ranked_first PASSED
tests/test_signals.py::TestFusionEngine::test_explanation_generated PASSED
tests/test_signals.py::TestFusionEngine::test_signal_breakdown_present PASSED
tests/test_signals.py::TestFusionEngine::test_empty_meeting_returns_empty PASSED
tests/test_signals.py::TestFusionEngine::test_no_crash_with_missing_signals PASSED
tests/test_signals.py::TestScenarioIntegration::test_scenario_0_normal_interview PASSED
tests/test_signals.py::TestScenarioIntegration::test_scenario_1_nickname_candidate PASSED
tests/test_signals.py::TestScenarioIntegration::test_scenario_2_device_name PASSED
tests/test_signals.py::TestScenarioIntegration::test_scenario_3_wrong_metadata PASSED
tests/test_signals.py::TestScenarioIntegration::test_scenario_4_multi_interviewer PASSED
tests/test_signals.py::TestScenarioIntegration::test_scenario_5_name_change PASSED
tests/test_signals.py::TestScenarioIntegration::test_all_scenarios_find_a_candidate PASSED
========================= 29 passed in 0.30s ==========================
```

### Interactive Dashboard Testing

Each scenario was also tested interactively through the web dashboard:
- **Step-by-step mode** — Verify that confidence updates meaningfully after each event
- **Play-all mode** — Verify smooth real-time animation and final verdict
- **WebSocket stability** — Multiple browser tabs connected simultaneously

---

## Edge Cases Tested

### 1. Device Name as Display Name (Scenario 3)
**Challenge:** Candidate joins as "MacBook Pro" — no name information available.
**Result:** ✅ System detects the device name pattern, assigns a slight candidate lean (since the other participant matches a known interviewer), and gains full confidence after the transcript confirms identity.

### 2. Nickname vs. Full Name (Scenario 2)
**Challenge:** Expected "Michael Johnson" but participant joins as "Mike J".
**Result:** ✅ Fuzzy matching combined with nickname expansion ("Mike" → "Michael") produces a 68% name match score. Behavioral + transcript signals push total confidence to ~90%.

### 3. Wrong Name in Metadata (Scenario 4)
**Challenge:** Metadata says "Robert Chen" but real candidate is "Lisa Chen". Names share a last name but different first names.
**Result:** ✅ Name signal gives a partial match (last name "Chen"). Email match confirms identity. Transcript signal detects self-introduction ("I'm Lisa Chen"). System correctly identifies Lisa despite metadata error.

### 4. Five Participants Including Silent Observers (Scenario 5)
**Challenge:** 2 interviewers (Emily Watson, Tom Anderson), 2 silent observers (HR Recording, Meeting Notes Bot), and the candidate (Raj Patel).
**Result:** ✅ Elimination logic removes known interviewers. Behavior signal flags silent observers (no speaking, no webcam). Candidate correctly identified with high confidence.

### 5. Name Change Mid-Meeting (Scenario 6)
**Challenge:** Candidate joins as "jlee_laptop", later changes to "Jessica Lee".
**Result:** ✅ Name history tracking captures both names. After the name change, the name signal jumps significantly. Email-derived name matching ("jlee" → "Jessica Lee") provides early evidence before the rename.

### 6. No External Metadata
**Challenge:** What if we know nothing about who the candidate is?
**Result:** ✅ System falls back to behavioral and transcript signals. Scores are less certain (calibration keeps them near 50%) but the system still identifies the most candidate-like participant.

### 7. Single Participant
**Challenge:** Only one person in the meeting.
**Result:** ✅ Single participant is marked as the predicted candidate. No normalization artifacts.

### 8. Empty Meeting
**Challenge:** No participants at all.
**Result:** ✅ Returns an empty verdict list without errors.

### 9. Analyzer Failure Resilience
**Challenge:** What if one signal analyzer crashes?
**Result:** ✅ Fusion engine catches exceptions per-analyzer and continues with remaining signals. The system degrades gracefully rather than failing completely.

---

## Accuracy

### Scenario Results Summary

| Scenario | Correct Candidate | Identified? | Confident Final Score? |
|----------|-------------------|-------------|-----------------------|
| 1. Normal Interview | Priya Sharma | ✅ Yes | Yes, High |
| 2. Nickname ("Mike J") | Mike J (Michael Johnson) | ✅ Yes | Yes, High |
| 3. Device Name ("MacBook Pro") | Aisha P (was MacBook Pro) | ✅ Yes | Yes, High |
| 4. Wrong Metadata | Lisa Chen | ✅ Yes | Yes, High |
| 5. Multi-Interviewer (5 people) | Raj Patel | ✅ Yes | Yes, High |
| 6. Name Change | Jessica Lee (was jlee_laptop) | ✅ Yes | Yes, High |

**Overall accuracy: 6/6 scenarios (100%) correctly identified.**

> **Note:** The updated soft normalization strategy allows for a dynamic confidence score that better reflects the certainty of the model based on available evidence, rather than stretching all scenarios into an artificial 10-90% range.

---

## Limitations

### 1. No Video/Audio Analysis
The current system does not process actual video or audio streams. It relies on metadata about webcam and speaking states rather than analyzing the media directly. In production, video-based face recognition and voice biometrics would significantly strengthen identification.

### 2. English-Only (Mostly)
While the LLM analysis can handle multiple languages, the heuristic transcript keyword patterns are English-only. Interviews conducted entirely in other languages would rely solely on the LLM signal for semantic understanding.

### 3. In-Memory Persistent Learning
The feedback loop adjusts signal weights for future sessions, but this is currently stored in-memory. In production, this would need to be persisted to a database.

### 4. Simulated Events Only
The demo uses pre-built scenarios rather than connecting to real meeting platforms (Google Meet, Zoom, Teams). A production system would need platform-specific integrations for event extraction.

### 5. Ambiguous Edge Cases
If two participants exhibit nearly identical candidate-like behavior, no name match is available, and both speak equally with similar content, the system will report ~50% confidence for both and will not make a false-positive prediction. This is by design (graceful uncertainty), but it means the system occasionally "doesn't know" rather than guessing.

---

## Trade-offs

| Decision | Benefit | Cost |
|----------|---------|------|
| Dual-Layer Transcript Analysis (LLM + Heuristics) | Best of both worlds: Deep semantic understanding with a fast, deterministic fallback if the API fails | Higher API costs and slight latency when LLM is active |
| Weighted average fusion over Bayesian network | Simple, interpretable, easy to tune | Less rigorous probabilistic reasoning |
| Confidence calibration | Prevents overconfidence with limited evidence | Scores may feel "conservative" |
| Catch-all exception handling in fusion | One bad signal can't crash the system | Failures may be silently swallowed |
