"""
Sherlock — LLM-Powered Transcript Signal Analyzer

Uses Groq (LLaMA 3) to semantically analyze the transcript and
determine which participant is the interview candidate.

This is a HIGH-QUALITY signal that understands context, sarcasm,
and nuanced language far beyond keyword matching. It falls back
gracefully to a neutral score if the API is unavailable.

Capabilities:
  - Semantic role classification (candidate vs interviewer vs observer)
  - Context-aware self-introduction detection
  - Interview dynamic understanding
  - Confidence calibration based on evidence strength
"""

from __future__ import annotations

import os
import json
import re
from collections import defaultdict

from models.data_models import MeetingState, SignalScore
from signals.base_signal import BaseSignal


class LLMTranscriptSignal(BaseSignal):
    """
    Uses an LLM to analyze transcript content and classify
    participants as candidate, interviewer, or observer.
    
    Falls back to neutral scores (0.5) if the LLM API is
    unavailable, ensuring the system always works.
    """

    name = "llm_analysis"
    weight = 0.40  # high weight — LLM analysis is very informative

    def __init__(self):
        self._client = None
        self._model = "llama-3.3-70b-versatile"
        self._api_key = os.getenv("GROQ_API_KEY", "")
        self._last_result_cache: dict[str, dict] = {}
        self._min_transcript_entries = 2  # need at least 2 entries for LLM

    def _get_client(self):
        """Lazy-initialize the Groq client."""
        if self._client is None and self._api_key and self._api_key != "your_groq_api_key_here":
            try:
                from groq import Groq
                self._client = Groq(api_key=self._api_key)
            except Exception as e:
                print(f"[LLM Signal] Failed to initialize Groq client: {e}")
                self._client = None
        return self._client

    def analyze(self, state: MeetingState) -> list[SignalScore]:
        scores: list[SignalScore] = []
        transcript = state.transcript

        # If not enough transcript data, return neutral scores
        if len(transcript) < self._min_transcript_entries:
            for pid in state.participants:
                scores.append(
                    self._make_score(
                        participant_id=pid,
                        score=0.5,
                        reasoning="Insufficient transcript data for LLM analysis",
                        sub_signals={"llm_confidence": 0.0, "llm_available": 0.0},
                    )
                )
            return scores

        # Try LLM analysis
        client = self._get_client()
        if client is None:
            # No API key or client failed — return neutral
            for pid in state.participants:
                scores.append(
                    self._make_score(
                        participant_id=pid,
                        score=0.5,
                        reasoning="LLM analysis unavailable (no API key configured)",
                        sub_signals={"llm_confidence": 0.0, "llm_available": 0.0},
                    )
                )
            return scores

        # Build the analysis
        try:
            llm_result = self._run_llm_analysis(client, state)
            scores = self._parse_llm_result(llm_result, state)
        except Exception as e:
            print(f"[LLM Signal] Analysis failed: {e}")
            for pid in state.participants:
                scores.append(
                    self._make_score(
                        participant_id=pid,
                        score=0.5,
                        reasoning=f"LLM analysis encountered an error: {str(e)[:100]}",
                        sub_signals={"llm_confidence": 0.0, "llm_available": 1.0},
                    )
                )

        return scores

    def _run_llm_analysis(self, client, state: MeetingState) -> dict:
        """
        Call the LLM with the transcript and meeting context
        to classify each participant.
        """
        # Build context
        participant_info = []
        for pid, p in state.participants.items():
            info = {
                "id": pid,
                "display_name": p.display_name,
                "name_history": p.name_history if len(p.name_history) > 1 else [],
                "has_webcam": p.is_webcam_on,
                "speaking_duration_sec": round(p.total_speaking_duration_sec, 1),
                "speaking_segments": p.speaking_segments,
            }
            participant_info.append(info)

        # Build transcript text
        transcript_lines = []
        for entry in state.transcript[-20:]:  # last 20 entries to keep context window manageable
            transcript_lines.append(f"[{entry.speaker_name}]: {entry.text}")

        # Build metadata context
        meta_context = ""
        if state.metadata.candidate_name:
            meta_context += f"Expected candidate name: {state.metadata.candidate_name}\n"
        if state.metadata.candidate_email:
            meta_context += f"Expected candidate email: {state.metadata.candidate_email}\n"
        if state.metadata.interviewer_names:
            meta_context += f"Known interviewer(s): {', '.join(state.metadata.interviewer_names)}\n"

        prompt = f"""You are an AI system that identifies the interview candidate in a meeting.

MEETING CONTEXT:
{meta_context if meta_context else "No external metadata available."}

PARTICIPANTS:
{json.dumps(participant_info, indent=2)}

TRANSCRIPT:
{chr(10).join(transcript_lines)}

TASK: Analyze the transcript and participant behavior to determine which participant is the INTERVIEW CANDIDATE (the person being interviewed for a job).

Consider:
1. Who introduces themselves as an applicant/candidate?
2. Who describes their experience, projects, or qualifications?
3. Who asks interview-style questions vs who answers them?
4. Who uses phrases like "I applied for...", "In my previous role...", "I built..."?
5. Who matches the expected candidate name (if provided)?

IMPORTANT: Respond ONLY with valid JSON in this exact format, no other text:
{{
  "analysis": {{
    "<participant_id>": {{
      "role": "candidate" | "interviewer" | "observer",
      "confidence": 0.0 to 1.0,
      "reasoning": "brief explanation"
    }}
  }},
  "predicted_candidate_id": "<participant_id>",
  "overall_confidence": 0.0 to 1.0
}}"""

        response = client.chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a precise analytical AI. You classify meeting participants as candidate, interviewer, or observer. Always respond with valid JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,  # low temperature for deterministic analysis
            max_tokens=1024,
        )

        result_text = response.choices[0].message.content.strip()
        
        # Extract JSON from response (handle markdown code blocks)
        json_match = re.search(r'\{[\s\S]*\}', result_text)
        if json_match:
            result_text = json_match.group(0)
        
        result = json.loads(result_text)
        self._last_result_cache = result
        return result

    def _parse_llm_result(
        self, llm_result: dict, state: MeetingState
    ) -> list[SignalScore]:
        """Convert LLM JSON output into SignalScore objects."""
        scores: list[SignalScore] = []
        analysis = llm_result.get("analysis", {})
        predicted_id = llm_result.get("predicted_candidate_id", "")
        overall_conf = llm_result.get("overall_confidence", 0.5)

        for pid, participant in state.participants.items():
            participant_analysis = analysis.get(pid, {})
            role = participant_analysis.get("role", "unknown")
            confidence = participant_analysis.get("confidence", 0.5)
            reasoning = participant_analysis.get("reasoning", "No LLM analysis available")

            # Convert role + confidence into a candidate likelihood score
            if role == "candidate":
                score = 0.5 + (confidence * 0.5)  # 0.5 to 1.0
            elif role == "interviewer":
                score = 0.5 - (confidence * 0.35)  # 0.15 to 0.5
            elif role == "observer":
                score = 0.5 - (confidence * 0.4)  # 0.1 to 0.5
            else:
                score = 0.5  # unknown

            sub_signals = {
                "llm_confidence": confidence,
                "llm_available": 1.0,
                "is_predicted_candidate": 1.0 if pid == predicted_id else 0.0,
                "overall_model_confidence": overall_conf,
            }

            prefix = "🤖 LLM: " if role == "candidate" else "🤖 "
            scores.append(
                self._make_score(
                    participant_id=pid,
                    score=max(0.0, min(1.0, score)),
                    reasoning=f"{prefix}{reasoning}",
                    sub_signals=sub_signals,
                )
            )

        return scores
