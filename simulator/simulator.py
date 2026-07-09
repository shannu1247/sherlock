"""
Sherlock — Meeting Simulator

Generates realistic meeting event sequences for demo and testing.
Each scenario simulates a real-world interview situation with
increasing difficulty.

Scenarios:
  1. Normal Interview — easy: name matches perfectly
  2. Nickname Candidate — medium: "Mike" vs "Michael Johnson"
  3. Device Name Join — hard: candidate joins as "MacBook Pro"
  4. Wrong Metadata — hard: interviewer entered wrong candidate name
  5. Multi-Interviewer + Observers — nightmare: 5 participants
  6. Name Change Mid-Meeting — hard: candidate renames themselves
"""

from __future__ import annotations

from datetime import datetime, timedelta

from models.data_models import (
    EventType,
    ExternalMetadata,
    MeetingEvent,
    MeetingState,
)


class Scenario:
    """A pre-built meeting scenario with metadata and events."""

    def __init__(
        self,
        name: str,
        description: str,
        difficulty: str,
        metadata: ExternalMetadata,
        events: list[MeetingEvent],
    ):
        self.name = name
        self.description = description
        self.difficulty = difficulty
        self.metadata = metadata
        self.events = events


class MeetingSimulator:
    """
    Generates and plays back meeting scenarios.
    """

    def __init__(self):
        self.scenarios = self._build_scenarios()

    def get_scenario_list(self) -> list[dict]:
        """Return a summary list of all available scenarios."""
        return [
            {
                "id": i,
                "name": s.name,
                "description": s.description,
                "difficulty": s.difficulty,
                "n_events": len(s.events),
            }
            for i, s in enumerate(self.scenarios)
        ]

    def get_scenario(self, scenario_id: int) -> Scenario:
        """Get a specific scenario by ID."""
        if 0 <= scenario_id < len(self.scenarios):
            return self.scenarios[scenario_id]
        raise ValueError(f"Invalid scenario ID: {scenario_id}")

    def create_meeting_state(self, scenario_id: int) -> MeetingState:
        """Create a fresh MeetingState for a scenario."""
        scenario = self.get_scenario(scenario_id)
        state = MeetingState()
        state.metadata = scenario.metadata
        return state

    def play_events(
        self, state: MeetingState, scenario_id: int, up_to_event: int | None = None
    ) -> MeetingState:
        """
        Apply events from a scenario to the state.
        If up_to_event is specified, only apply events up to that index.
        """
        scenario = self.get_scenario(scenario_id)
        events = scenario.events[:up_to_event] if up_to_event else scenario.events

        for event in events:
            state.apply_event(event)

        return state

    # ── Scenario builders ────────────────────────────────────────────────

    def _build_scenarios(self) -> list[Scenario]:
        return [
            self._scenario_normal(),
            self._scenario_nickname(),
            self._scenario_device_name(),
            self._scenario_wrong_metadata(),
            self._scenario_multi_interviewer(),
            self._scenario_name_change(),
        ]

    def _scenario_normal(self) -> Scenario:
        """Scenario 1: Normal interview — name matches, straightforward."""
        t = datetime(2024, 3, 15, 10, 0, 0)

        metadata = ExternalMetadata(
            candidate_name="Priya Sharma",
            candidate_email="priya.sharma@gmail.com",
            interviewer_names=["Alex Chen"],
            scheduled_time=t,
            calendar_invite_title="Technical Interview - Priya Sharma - SWE Intern",
        )

        events = [
            MeetingEvent(
                timestamp=t,
                event_type=EventType.MEETING_START,
                participant_id="system",
                description="Meeting started",
            ),
            MeetingEvent(
                timestamp=t + timedelta(seconds=10),
                event_type=EventType.PARTICIPANT_JOIN,
                participant_id="p1",
                data={"display_name": "Alex Chen", "email": "alex.chen@company.com"},
                description="Alex Chen (interviewer) joins",
            ),
            MeetingEvent(
                timestamp=t + timedelta(seconds=15),
                event_type=EventType.WEBCAM_ON,
                participant_id="p1",
                description="Alex turns on webcam",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=1),
                event_type=EventType.PARTICIPANT_JOIN,
                participant_id="p2",
                data={"display_name": "Priya Sharma", "email": "priya.sharma@gmail.com"},
                description="Priya Sharma (candidate) joins",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=1, seconds=5),
                event_type=EventType.WEBCAM_ON,
                participant_id="p2",
                description="Priya turns on webcam",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=1, seconds=30),
                event_type=EventType.SPEAKING_START,
                participant_id="p1",
                description="Alex starts speaking",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=1, seconds=45),
                event_type=EventType.TRANSCRIPT_UPDATE,
                participant_id="p1",
                data={
                    "speaker_name": "Alex Chen",
                    "text": "Hi Priya! Thanks for joining. I'm Alex, I'll be interviewing you today for the SWE intern position. Let's get started — can you tell me about yourself?",
                },
                description="Alex introduces and asks first question",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=2),
                event_type=EventType.SPEAKING_STOP,
                participant_id="p1",
                data={"duration_sec": 30},
                description="Alex stops speaking",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=2, seconds=5),
                event_type=EventType.SPEAKING_START,
                participant_id="p2",
                description="Priya starts speaking",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=2, seconds=10),
                event_type=EventType.TRANSCRIPT_UPDATE,
                participant_id="p2",
                data={
                    "speaker_name": "Priya Sharma",
                    "text": "Hi Alex! Thank you for having me. I'm Priya, I'm a third-year CS student. I've been working on machine learning projects and I built a real-time object detection system as my capstone project. I'm really excited about this opportunity.",
                },
                description="Priya introduces herself",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=3, seconds=30),
                event_type=EventType.SPEAKING_STOP,
                participant_id="p2",
                data={"duration_sec": 85},
                description="Priya stops speaking",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=3, seconds=35),
                event_type=EventType.SPEAKING_START,
                participant_id="p1",
                description="Alex asks next question",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=3, seconds=40),
                event_type=EventType.TRANSCRIPT_UPDATE,
                participant_id="p1",
                data={
                    "speaker_name": "Alex Chen",
                    "text": "That sounds great. Can you walk me through your object detection project? What architecture did you use and why?",
                },
                description="Alex asks technical question",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=4),
                event_type=EventType.SPEAKING_STOP,
                participant_id="p1",
                data={"duration_sec": 25},
                description="Alex stops speaking",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=4, seconds=5),
                event_type=EventType.SPEAKING_START,
                participant_id="p2",
                description="Priya responds with technical detail",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=4, seconds=10),
                event_type=EventType.TRANSCRIPT_UPDATE,
                participant_id="p2",
                data={
                    "speaker_name": "Priya Sharma",
                    "text": "Sure! I used YOLOv5 as the base architecture because it offers a good balance between speed and accuracy. In my previous internship at a robotics startup, I had experience with computer vision pipelines, so I knew real-time inference was critical.",
                },
                description="Priya gives detailed technical answer",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=6),
                event_type=EventType.SPEAKING_STOP,
                participant_id="p2",
                data={"duration_sec": 115},
                description="Priya stops speaking",
            ),
        ]

        return Scenario(
            name="Normal Interview",
            description="Standard 1:1 interview. Candidate name matches perfectly. The easiest scenario.",
            difficulty="🟢 Easy",
            metadata=metadata,
            events=events,
        )

    def _scenario_nickname(self) -> Scenario:
        """Scenario 2: Candidate joins with nickname — 'Mike' vs 'Michael Johnson'."""
        t = datetime(2024, 3, 15, 14, 0, 0)

        metadata = ExternalMetadata(
            candidate_name="Michael Johnson",
            candidate_email="m.johnson@university.edu",
            interviewer_names=["Sarah Williams"],
            scheduled_time=t,
            calendar_invite_title="Interview - Michael Johnson - Backend Engineer",
        )

        events = [
            MeetingEvent(
                timestamp=t,
                event_type=EventType.MEETING_START,
                participant_id="system",
                description="Meeting started",
            ),
            MeetingEvent(
                timestamp=t + timedelta(seconds=30),
                event_type=EventType.PARTICIPANT_JOIN,
                participant_id="p1",
                data={"display_name": "Sarah Williams"},
                description="Interviewer joins",
            ),
            MeetingEvent(
                timestamp=t + timedelta(seconds=35),
                event_type=EventType.WEBCAM_ON,
                participant_id="p1",
                description="Sarah turns on webcam",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=1, seconds=20),
                event_type=EventType.PARTICIPANT_JOIN,
                participant_id="p2",
                data={"display_name": "Mike J"},  # nickname!
                description="Candidate joins with nickname 'Mike J'",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=1, seconds=25),
                event_type=EventType.WEBCAM_ON,
                participant_id="p2",
                description="Mike turns on webcam",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=1, seconds=45),
                event_type=EventType.SPEAKING_START,
                participant_id="p1",
                description="Sarah starts speaking",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=1, seconds=50),
                event_type=EventType.TRANSCRIPT_UPDATE,
                participant_id="p1",
                data={
                    "speaker_name": "Sarah Williams",
                    "text": "Hey there! You must be Michael? I'm Sarah, the hiring manager for the backend team. Welcome to the interview!",
                },
                description="Sarah greets the candidate",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=2, seconds=15),
                event_type=EventType.SPEAKING_STOP,
                participant_id="p1",
                data={"duration_sec": 30},
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=2, seconds=20),
                event_type=EventType.SPEAKING_START,
                participant_id="p2",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=2, seconds=25),
                event_type=EventType.TRANSCRIPT_UPDATE,
                participant_id="p2",
                data={
                    "speaker_name": "Mike J",
                    "text": "Hey Sarah! Yeah, I'm Michael, everyone just calls me Mike. Thanks for the opportunity! I'm a senior CS student and I've been building distributed systems in Go for the past two years.",
                },
                description="Mike confirms his identity",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=3, seconds=30),
                event_type=EventType.SPEAKING_STOP,
                participant_id="p2",
                data={"duration_sec": 70},
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=3, seconds=35),
                event_type=EventType.SPEAKING_START,
                participant_id="p1",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=3, seconds=40),
                event_type=EventType.TRANSCRIPT_UPDATE,
                participant_id="p1",
                data={
                    "speaker_name": "Sarah Williams",
                    "text": "Awesome! Tell me about the most challenging distributed system problem you've solved.",
                },
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=4),
                event_type=EventType.SPEAKING_STOP,
                participant_id="p1",
                data={"duration_sec": 25},
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=4, seconds=5),
                event_type=EventType.SPEAKING_START,
                participant_id="p2",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=4, seconds=10),
                event_type=EventType.TRANSCRIPT_UPDATE,
                participant_id="p2",
                data={
                    "speaker_name": "Mike J",
                    "text": "So in my last internship, I worked on a message queue system that needed to handle 100K messages per second. I designed the partitioning strategy and implemented exactly-once delivery guarantees.",
                },
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=6),
                event_type=EventType.SPEAKING_STOP,
                participant_id="p2",
                data={"duration_sec": 115},
            ),
        ]

        return Scenario(
            name="Nickname Candidate",
            description="Candidate 'Michael Johnson' joins as 'Mike J'. Tests fuzzy name matching and nickname resolution.",
            difficulty="🟡 Medium",
            metadata=metadata,
            events=events,
        )

    def _scenario_device_name(self) -> Scenario:
        """Scenario 3: Candidate joins with device name 'MacBook Pro'."""
        t = datetime(2024, 3, 16, 9, 0, 0)

        metadata = ExternalMetadata(
            candidate_name="Aisha Patel",
            candidate_email="aisha.patel@gmail.com",
            interviewer_names=["David Kim"],
            scheduled_time=t,
            calendar_invite_title="Interview - Aisha Patel - Frontend Developer",
        )

        events = [
            MeetingEvent(
                timestamp=t,
                event_type=EventType.MEETING_START,
                participant_id="system",
            ),
            MeetingEvent(
                timestamp=t + timedelta(seconds=20),
                event_type=EventType.PARTICIPANT_JOIN,
                participant_id="p1",
                data={"display_name": "David Kim", "email": "david.kim@company.com"},
                description="Interviewer joins",
            ),
            MeetingEvent(
                timestamp=t + timedelta(seconds=25),
                event_type=EventType.WEBCAM_ON,
                participant_id="p1",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=2),
                event_type=EventType.PARTICIPANT_JOIN,
                participant_id="p2",
                data={"display_name": "MacBook Pro"},  # device name!
                description="Candidate joins with device name",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=2, seconds=10),
                event_type=EventType.WEBCAM_ON,
                participant_id="p2",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=2, seconds=30),
                event_type=EventType.SPEAKING_START,
                participant_id="p1",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=2, seconds=35),
                event_type=EventType.TRANSCRIPT_UPDATE,
                participant_id="p1",
                data={
                    "speaker_name": "David Kim",
                    "text": "Hi there! I can see someone joined but the name shows as MacBook Pro. Is that Aisha? I'm David, the frontend team lead.",
                },
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=3),
                event_type=EventType.SPEAKING_STOP,
                participant_id="p1",
                data={"duration_sec": 30},
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=3, seconds=5),
                event_type=EventType.SPEAKING_START,
                participant_id="p2",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=3, seconds=10),
                event_type=EventType.TRANSCRIPT_UPDATE,
                participant_id="p2",
                data={
                    "speaker_name": "MacBook Pro",
                    "text": "Yes, sorry about that! I'm Aisha. Let me fix my display name. I applied for the frontend developer position and I'm really excited to be here.",
                },
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=3, seconds=45),
                event_type=EventType.SPEAKING_STOP,
                participant_id="p2",
                data={"duration_sec": 40},
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=3, seconds=50),
                event_type=EventType.NAME_CHANGE,
                participant_id="p2",
                data={"new_name": "Aisha P"},
                description="Candidate fixes display name",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=4),
                event_type=EventType.SPEAKING_START,
                participant_id="p1",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=4, seconds=5),
                event_type=EventType.TRANSCRIPT_UPDATE,
                participant_id="p1",
                data={
                    "speaker_name": "David Kim",
                    "text": "No worries at all! So Aisha, tell me about your experience with React. What's the most complex UI you've built?",
                },
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=4, seconds=25),
                event_type=EventType.SPEAKING_STOP,
                participant_id="p1",
                data={"duration_sec": 25},
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=4, seconds=30),
                event_type=EventType.SPEAKING_START,
                participant_id="p2",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=4, seconds=35),
                event_type=EventType.TRANSCRIPT_UPDATE,
                participant_id="p2",
                data={
                    "speaker_name": "Aisha P",
                    "text": "I built a real-time collaborative whiteboard using React and WebSockets. It supported multiple users drawing simultaneously with conflict resolution. I also implemented undo/redo with a CRDT-based approach.",
                },
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=6, seconds=30),
                event_type=EventType.SPEAKING_STOP,
                participant_id="p2",
                data={"duration_sec": 120},
            ),
        ]

        return Scenario(
            name="Device Name Join",
            description="Candidate joins as 'MacBook Pro', later fixes to 'Aisha P'. Tests device name detection and name change handling.",
            difficulty="🔴 Hard",
            metadata=metadata,
            events=events,
        )

    def _scenario_wrong_metadata(self) -> Scenario:
        """Scenario 4: Wrong candidate name in metadata."""
        t = datetime(2024, 3, 16, 14, 0, 0)

        metadata = ExternalMetadata(
            candidate_name="Robert Chen",  # WRONG! Real candidate is Lisa Chen
            candidate_email="lisa.chen@email.com",
            interviewer_names=["James Wright"],
            scheduled_time=t,
            calendar_invite_title="Interview - Backend Engineer",
        )

        events = [
            MeetingEvent(
                timestamp=t,
                event_type=EventType.MEETING_START,
                participant_id="system",
            ),
            MeetingEvent(
                timestamp=t + timedelta(seconds=15),
                event_type=EventType.PARTICIPANT_JOIN,
                participant_id="p1",
                data={"display_name": "James Wright"},
                description="Interviewer joins",
            ),
            MeetingEvent(
                timestamp=t + timedelta(seconds=20),
                event_type=EventType.WEBCAM_ON,
                participant_id="p1",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=1),
                event_type=EventType.PARTICIPANT_JOIN,
                participant_id="p2",
                data={"display_name": "Lisa Chen", "email": "lisa.chen@email.com"},
                description="Real candidate joins (name doesn't match metadata)",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=1, seconds=5),
                event_type=EventType.WEBCAM_ON,
                participant_id="p2",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=1, seconds=30),
                event_type=EventType.SPEAKING_START,
                participant_id="p1",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=1, seconds=35),
                event_type=EventType.TRANSCRIPT_UPDATE,
                participant_id="p1",
                data={
                    "speaker_name": "James Wright",
                    "text": "Hi! Welcome to the interview. I'm James from the engineering team. Let me pull up your resume... Let's start with you telling me about yourself.",
                },
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=2),
                event_type=EventType.SPEAKING_STOP,
                participant_id="p1",
                data={"duration_sec": 30},
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=2, seconds=5),
                event_type=EventType.SPEAKING_START,
                participant_id="p2",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=2, seconds=10),
                event_type=EventType.TRANSCRIPT_UPDATE,
                participant_id="p2",
                data={
                    "speaker_name": "Lisa Chen",
                    "text": "Hi James! I'm Lisa Chen. I applied for the backend engineer position through your careers page. I'm currently working as a junior developer at a fintech startup where I focus on API development and database optimization.",
                },
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=3, seconds=30),
                event_type=EventType.SPEAKING_STOP,
                participant_id="p2",
                data={"duration_sec": 85},
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=3, seconds=35),
                event_type=EventType.SPEAKING_START,
                participant_id="p1",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=3, seconds=40),
                event_type=EventType.TRANSCRIPT_UPDATE,
                participant_id="p1",
                data={
                    "speaker_name": "James Wright",
                    "text": "Great background! Can you describe a time when you had to optimize a slow database query? What was your approach?",
                },
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=4),
                event_type=EventType.SPEAKING_STOP,
                participant_id="p1",
                data={"duration_sec": 25},
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=4, seconds=5),
                event_type=EventType.SPEAKING_START,
                participant_id="p2",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=4, seconds=10),
                event_type=EventType.TRANSCRIPT_UPDATE,
                participant_id="p2",
                data={
                    "speaker_name": "Lisa Chen",
                    "text": "At my current job, we had a reporting query that took 45 seconds. I analyzed the execution plan, added composite indexes, and restructured the query to avoid a full table scan. Got it down to 200ms.",
                },
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=6),
                event_type=EventType.SPEAKING_STOP,
                participant_id="p2",
                data={"duration_sec": 115},
            ),
        ]

        return Scenario(
            name="Wrong Metadata",
            description="Metadata says 'Robert Chen' but real candidate is 'Lisa Chen'. Email matches though. Tests handling of incorrect external data.",
            difficulty="🔴 Hard",
            metadata=metadata,
            events=events,
        )

    def _scenario_multi_interviewer(self) -> Scenario:
        """Scenario 5: Multiple interviewers + silent observers. The nightmare scenario."""
        t = datetime(2024, 3, 17, 11, 0, 0)

        metadata = ExternalMetadata(
            candidate_name="Raj Patel",
            candidate_email="raj.patel@outlook.com",
            interviewer_names=["Emily Watson", "Tom Anderson"],
            scheduled_time=t,
            calendar_invite_title="Panel Interview - Raj Patel - Senior SWE",
        )

        events = [
            MeetingEvent(
                timestamp=t,
                event_type=EventType.MEETING_START,
                participant_id="system",
            ),
            # Interviewers join first
            MeetingEvent(
                timestamp=t + timedelta(seconds=10),
                event_type=EventType.PARTICIPANT_JOIN,
                participant_id="p1",
                data={"display_name": "Emily Watson"},
            ),
            MeetingEvent(
                timestamp=t + timedelta(seconds=15),
                event_type=EventType.WEBCAM_ON,
                participant_id="p1",
            ),
            MeetingEvent(
                timestamp=t + timedelta(seconds=30),
                event_type=EventType.PARTICIPANT_JOIN,
                participant_id="p2",
                data={"display_name": "Tom Anderson"},
            ),
            MeetingEvent(
                timestamp=t + timedelta(seconds=35),
                event_type=EventType.WEBCAM_ON,
                participant_id="p2",
            ),
            # Silent observer joins
            MeetingEvent(
                timestamp=t + timedelta(seconds=45),
                event_type=EventType.PARTICIPANT_JOIN,
                participant_id="p3",
                data={"display_name": "HR Recording"},
                description="Silent HR observer joins",
            ),
            # Another observer
            MeetingEvent(
                timestamp=t + timedelta(minutes=1),
                event_type=EventType.PARTICIPANT_JOIN,
                participant_id="p4",
                data={"display_name": "Meeting Notes Bot"},
                description="Meeting bot joins",
            ),
            # Candidate joins
            MeetingEvent(
                timestamp=t + timedelta(minutes=1, seconds=30),
                event_type=EventType.PARTICIPANT_JOIN,
                participant_id="p5",
                data={"display_name": "Raj Patel", "email": "raj.patel@outlook.com"},
                description="Candidate joins",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=1, seconds=35),
                event_type=EventType.WEBCAM_ON,
                participant_id="p5",
            ),
            # Interview begins
            MeetingEvent(
                timestamp=t + timedelta(minutes=2),
                event_type=EventType.SPEAKING_START,
                participant_id="p1",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=2, seconds=5),
                event_type=EventType.TRANSCRIPT_UPDATE,
                participant_id="p1",
                data={
                    "speaker_name": "Emily Watson",
                    "text": "Hi Raj! Welcome. I'm Emily, the engineering director, and Tom here is the senior architect. We also have some observers on the call. Shall we get started? Tell us about your most impactful project.",
                },
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=2, seconds=45),
                event_type=EventType.SPEAKING_STOP,
                participant_id="p1",
                data={"duration_sec": 45},
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=2, seconds=50),
                event_type=EventType.SPEAKING_START,
                participant_id="p5",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=2, seconds=55),
                event_type=EventType.TRANSCRIPT_UPDATE,
                participant_id="p5",
                data={
                    "speaker_name": "Raj Patel",
                    "text": "Thank you Emily, Tom. I'm Raj, and I'm excited about this senior SWE role. The most impactful project I led was a microservices migration at my current company. We decomposed a monolith serving 50M users into 12 services, reducing deployment time from 4 hours to 15 minutes.",
                },
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=4, seconds=30),
                event_type=EventType.SPEAKING_STOP,
                participant_id="p5",
                data={"duration_sec": 100},
            ),
            # Second interviewer asks a question
            MeetingEvent(
                timestamp=t + timedelta(minutes=4, seconds=35),
                event_type=EventType.SPEAKING_START,
                participant_id="p2",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=4, seconds=40),
                event_type=EventType.TRANSCRIPT_UPDATE,
                participant_id="p2",
                data={
                    "speaker_name": "Tom Anderson",
                    "text": "Impressive. How did you handle data consistency across the microservices? Did you use the saga pattern or something else?",
                },
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=5),
                event_type=EventType.SPEAKING_STOP,
                participant_id="p2",
                data={"duration_sec": 25},
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=5, seconds=5),
                event_type=EventType.SPEAKING_START,
                participant_id="p5",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=5, seconds=10),
                event_type=EventType.TRANSCRIPT_UPDATE,
                participant_id="p5",
                data={
                    "speaker_name": "Raj Patel",
                    "text": "Great question, Tom. We used a combination — saga pattern for order workflows and event sourcing for audit trails. I designed the compensating transaction logic to handle partial failures gracefully.",
                },
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=7),
                event_type=EventType.SPEAKING_STOP,
                participant_id="p5",
                data={"duration_sec": 115},
            ),
        ]

        return Scenario(
            name="Multi-Interviewer + Observers",
            description="Panel interview with 2 interviewers, 2 silent observers (HR + bot), and the candidate. Tests elimination and participant count reasoning.",
            difficulty="🔴 Nightmare",
            metadata=metadata,
            events=events,
        )

    def _scenario_name_change(self) -> Scenario:
        """Scenario 6: Candidate changes display name mid-meeting."""
        t = datetime(2024, 3, 18, 15, 0, 0)

        metadata = ExternalMetadata(
            candidate_name="Jessica Lee",
            candidate_email="jlee@university.edu",
            interviewer_names=["Marcus Brown"],
            scheduled_time=t,
            calendar_invite_title="Interview - Jessica Lee - Data Scientist",
        )

        events = [
            MeetingEvent(
                timestamp=t,
                event_type=EventType.MEETING_START,
                participant_id="system",
            ),
            MeetingEvent(
                timestamp=t + timedelta(seconds=20),
                event_type=EventType.PARTICIPANT_JOIN,
                participant_id="p1",
                data={"display_name": "Marcus Brown"},
            ),
            MeetingEvent(
                timestamp=t + timedelta(seconds=25),
                event_type=EventType.WEBCAM_ON,
                participant_id="p1",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=1, seconds=10),
                event_type=EventType.PARTICIPANT_JOIN,
                participant_id="p2",
                data={"display_name": "jlee_laptop"},  # Generic name
                description="Candidate joins with generic name",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=1, seconds=15),
                event_type=EventType.WEBCAM_ON,
                participant_id="p2",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=1, seconds=30),
                event_type=EventType.SPEAKING_START,
                participant_id="p1",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=1, seconds=35),
                event_type=EventType.TRANSCRIPT_UPDATE,
                participant_id="p1",
                data={
                    "speaker_name": "Marcus Brown",
                    "text": "Hello! Is that Jessica? I see you joined as jlee_laptop. I'm Marcus, the lead data scientist. Thanks for coming in today!",
                },
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=2),
                event_type=EventType.SPEAKING_STOP,
                participant_id="p1",
                data={"duration_sec": 30},
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=2, seconds=5),
                event_type=EventType.SPEAKING_START,
                participant_id="p2",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=2, seconds=10),
                event_type=EventType.TRANSCRIPT_UPDATE,
                participant_id="p2",
                data={
                    "speaker_name": "jlee_laptop",
                    "text": "Hi Marcus! Yes, this is Jessica. Sorry about the name, let me change it. I'm a data science graduate student and I've been working on NLP projects using transformer models.",
                },
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=2, seconds=45),
                event_type=EventType.SPEAKING_STOP,
                participant_id="p2",
                data={"duration_sec": 40},
            ),
            # Name change happens
            MeetingEvent(
                timestamp=t + timedelta(minutes=2, seconds=50),
                event_type=EventType.NAME_CHANGE,
                participant_id="p2",
                data={"new_name": "Jessica Lee"},
                description="Candidate changes name to real name",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=3),
                event_type=EventType.SPEAKING_START,
                participant_id="p1",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=3, seconds=5),
                event_type=EventType.TRANSCRIPT_UPDATE,
                participant_id="p1",
                data={
                    "speaker_name": "Marcus Brown",
                    "text": "No problem! So Jessica, can you walk me through your experience with transformer architectures? Have you fine-tuned any models?",
                },
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=3, seconds=25),
                event_type=EventType.SPEAKING_STOP,
                participant_id="p1",
                data={"duration_sec": 25},
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=3, seconds=30),
                event_type=EventType.SPEAKING_START,
                participant_id="p2",
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=3, seconds=35),
                event_type=EventType.TRANSCRIPT_UPDATE,
                participant_id="p2",
                data={
                    "speaker_name": "Jessica Lee",
                    "text": "Absolutely! In my thesis project, I fine-tuned BERT for medical document classification. I built a custom data pipeline, handled class imbalance with focal loss, and achieved 94% F1 score on a dataset of 50,000 clinical notes.",
                },
            ),
            MeetingEvent(
                timestamp=t + timedelta(minutes=5, seconds=30),
                event_type=EventType.SPEAKING_STOP,
                participant_id="p2",
                data={"duration_sec": 120},
            ),
            # Candidate shares screen for code walkthrough
            MeetingEvent(
                timestamp=t + timedelta(minutes=5, seconds=35),
                event_type=EventType.SCREEN_SHARE_START,
                participant_id="p2",
                description="Jessica shares screen to show code",
            ),
        ]

        return Scenario(
            name="Name Change Mid-Meeting",
            description="Candidate joins as 'jlee_laptop', later changes to 'Jessica Lee'. Tests name history tracking and identity continuity.",
            difficulty="🔴 Hard",
            metadata=metadata,
            events=events,
        )
