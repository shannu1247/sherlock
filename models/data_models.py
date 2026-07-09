"""
Sherlock Candidate Identifier — Data Models

Pydantic models representing meeting participants, events, signals,
and the overall meeting state. These are the shared data contracts
used across every module.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ── Enums ────────────────────────────────────────────────────────────────

class EventType(str, Enum):
    """Types of meeting events the system can observe."""
    PARTICIPANT_JOIN = "participant_join"
    PARTICIPANT_LEAVE = "participant_leave"
    WEBCAM_ON = "webcam_on"
    WEBCAM_OFF = "webcam_off"
    SCREEN_SHARE_START = "screen_share_start"
    SCREEN_SHARE_STOP = "screen_share_stop"
    SPEAKING_START = "speaking_start"
    SPEAKING_STOP = "speaking_stop"
    TRANSCRIPT_UPDATE = "transcript_update"
    NAME_CHANGE = "name_change"
    MEETING_START = "meeting_start"
    MEETING_END = "meeting_end"


class ParticipantRole(str, Enum):
    """Possible roles for a meeting participant."""
    CANDIDATE = "candidate"
    INTERVIEWER = "interviewer"
    OBSERVER = "observer"
    UNKNOWN = "unknown"


# ── Core Models ──────────────────────────────────────────────────────────

class Participant(BaseModel):
    """Represents a single meeting participant."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    display_name: str
    email: Optional[str] = None
    join_time: Optional[datetime] = None
    leave_time: Optional[datetime] = None
    is_webcam_on: bool = False
    is_screen_sharing: bool = False
    is_speaking: bool = False
    total_speaking_duration_sec: float = 0.0
    speaking_segments: int = 0
    name_history: list[str] = Field(default_factory=list)

    def model_post_init(self, __context) -> None:
        if self.display_name and self.display_name not in self.name_history:
            self.name_history.append(self.display_name)


class MeetingEvent(BaseModel):
    """A single event that occurs during a meeting."""
    timestamp: datetime
    event_type: EventType
    participant_id: str
    data: dict = Field(default_factory=dict)
    description: str = ""


class TranscriptEntry(BaseModel):
    """A single transcript utterance attributed to a speaker."""
    timestamp: datetime
    participant_id: str
    speaker_name: str
    text: str


class ExternalMetadata(BaseModel):
    """
    External information about the interview, provided before the meeting.
    This may be incomplete or incorrect (by design).
    """
    candidate_name: Optional[str] = None
    candidate_email: Optional[str] = None
    interviewer_names: list[str] = Field(default_factory=list)
    scheduled_time: Optional[datetime] = None
    calendar_invite_title: Optional[str] = None


# ── Signal Models ────────────────────────────────────────────────────────

class SignalScore(BaseModel):
    """
    A confidence signal produced by one analyzer for one participant.
    
    - score: 0.0 (definitely NOT the candidate) to 1.0 (definitely the candidate)
    - weight: how much this signal should influence the final decision
    - reasoning: human-readable explanation
    """
    signal_name: str
    participant_id: str
    score: float = Field(ge=0.0, le=1.0)
    weight: float = Field(ge=0.0, le=1.0, default=0.5)
    reasoning: str = ""
    sub_signals: dict[str, float] = Field(default_factory=dict)


class CandidateVerdict(BaseModel):
    """
    The fusion engine's final verdict for a single participant.
    """
    participant_id: str
    display_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    is_predicted_candidate: bool = False
    signal_breakdown: list[SignalScore] = Field(default_factory=list)
    explanation: str = ""


class MeetingState(BaseModel):
    """
    Complete snapshot of the current meeting state.
    Updated continuously as events arrive.
    """
    meeting_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    metadata: ExternalMetadata = Field(default_factory=ExternalMetadata)
    participants: dict[str, Participant] = Field(default_factory=dict)
    events: list[MeetingEvent] = Field(default_factory=list)
    transcript: list[TranscriptEntry] = Field(default_factory=list)
    verdicts: list[CandidateVerdict] = Field(default_factory=list)
    started_at: Optional[datetime] = None
    current_time: Optional[datetime] = None

    def get_participant(self, pid: str) -> Optional[Participant]:
        return self.participants.get(pid)

    def apply_event(self, event: MeetingEvent) -> None:
        """Apply a meeting event to update the state."""
        self.events.append(event)
        self.current_time = event.timestamp
        pid = event.participant_id
        p = self.participants.get(pid)

        if event.event_type == EventType.MEETING_START:
            self.started_at = event.timestamp
            return

        if event.event_type == EventType.PARTICIPANT_JOIN:
            if p is None:
                p = Participant(
                    id=pid,
                    display_name=event.data.get("display_name", f"Participant-{pid}"),
                    email=event.data.get("email"),
                    join_time=event.timestamp,
                )
                self.participants[pid] = p
            else:
                p.join_time = event.timestamp
            return

        if p is None:
            return

        if event.event_type == EventType.PARTICIPANT_LEAVE:
            p.leave_time = event.timestamp
        elif event.event_type == EventType.WEBCAM_ON:
            p.is_webcam_on = True
        elif event.event_type == EventType.WEBCAM_OFF:
            p.is_webcam_on = False
        elif event.event_type == EventType.SCREEN_SHARE_START:
            p.is_screen_sharing = True
        elif event.event_type == EventType.SCREEN_SHARE_STOP:
            p.is_screen_sharing = False
        elif event.event_type == EventType.SPEAKING_START:
            p.is_speaking = True
            p.speaking_segments += 1
        elif event.event_type == EventType.SPEAKING_STOP:
            p.is_speaking = False
            duration = event.data.get("duration_sec", 0)
            p.total_speaking_duration_sec += duration
        elif event.event_type == EventType.TRANSCRIPT_UPDATE:
            entry = TranscriptEntry(
                timestamp=event.timestamp,
                participant_id=pid,
                speaker_name=event.data.get("speaker_name", p.display_name),
                text=event.data.get("text", ""),
            )
            self.transcript.append(entry)
        elif event.event_type == EventType.NAME_CHANGE:
            old_name = p.display_name
            new_name = event.data.get("new_name", old_name)
            p.display_name = new_name
            if new_name not in p.name_history:
                p.name_history.append(new_name)
