"""
Sherlock Candidate Identifier -- FastAPI Application

Main application entry point. Provides:
  - REST API for scenario management and analysis
  - WebSocket endpoint for real-time updates
  - Web dashboard served via Jinja2 templates
"""

from __future__ import annotations

import asyncio
import json
import sys
import os
from contextlib import asynccontextmanager
from datetime import datetime

# Load .env BEFORE any other imports that might use env vars
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.data_models import MeetingState, CandidateVerdict
from engine.fusion_engine import FusionEngine
from simulator.simulator import MeetingSimulator


# ── App State ────────────────────────────────────────────────────────────

class AppState:
    """Global application state."""
    def __init__(self):
        self.simulator = MeetingSimulator()
        self.engine = FusionEngine()
        self.active_meeting: MeetingState | None = None
        self.active_scenario_id: int | None = None
        self.current_event_index: int = 0
        self.connected_clients: list[WebSocket] = []
        self.is_playing: bool = False
        self.confidence_history: list[dict] = []  # tracks confidence over time
        self.feedback_log: list[dict] = []  # stores user feedback for learning
        self.weight_adjustments: dict[str, float] = {}  # learned weight adjustments


app_state = AppState()


# ── FastAPI App ──────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("\n[Sherlock] Candidate Identifier -- Starting...")
    print("   Dashboard: http://localhost:8000")
    print("   API Docs:  http://localhost:8000/docs\n")
    yield
    print("\n[Sherlock] Shutting down.\n")


app = FastAPI(
    title="Sherlock Candidate Identifier",
    description="AI-powered interview candidate identification system",
    version="1.0.0",
    lifespan=lifespan,
)

templates = Jinja2Templates(directory=os.path.join(os.path.dirname(__file__), "templates"))


# ── Dashboard Route ──────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    """Serve the main dashboard."""
    scenarios = app_state.simulator.get_scenario_list()
    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={"scenarios": scenarios},
    )


# ── REST API Routes ──────────────────────────────────────────────────────

@app.get("/api/scenarios")
async def list_scenarios():
    """List all available meeting scenarios."""
    return app_state.simulator.get_scenario_list()


@app.post("/api/scenario/{scenario_id}/start")
async def start_scenario(scenario_id: int):
    """Initialize a scenario and prepare for playback."""
    try:
        scenario = app_state.simulator.get_scenario(scenario_id)
        app_state.active_meeting = app_state.simulator.create_meeting_state(scenario_id)
        app_state.active_scenario_id = scenario_id
        app_state.current_event_index = 0
        app_state.is_playing = False
        app_state.confidence_history = []  # reset history for new scenario

        return {
            "status": "ready",
            "scenario": scenario.name,
            "total_events": len(scenario.events),
            "metadata": {
                "candidate_name": scenario.metadata.candidate_name,
                "candidate_email": scenario.metadata.candidate_email,
                "interviewer_names": scenario.metadata.interviewer_names,
                "scheduled_time": scenario.metadata.scheduled_time.isoformat()
                if scenario.metadata.scheduled_time
                else None,
            },
        }
    except ValueError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})


@app.post("/api/feedback")
async def submit_feedback(request: Request):
    """Submit feedback on whether the prediction was correct.
    This enables the system to learn and adjust signal weights."""
    body = await request.json()
    correct_participant_id = body.get("correct_participant_id")
    scenario_id = body.get("scenario_id")
    was_correct = body.get("was_correct", False)

    feedback_entry = {
        "scenario_id": scenario_id,
        "correct_participant_id": correct_participant_id,
        "was_correct": was_correct,
        "timestamp": datetime.now().isoformat(),
    }
    app_state.feedback_log.append(feedback_entry)

    # Adjust signal weights based on feedback
    if not was_correct and app_state.active_meeting:
        # If prediction was wrong, boost signals that would have
        # correctly identified the participant and reduce those that didn't
        for verdict in app_state.active_meeting.verdicts:
            if verdict.participant_id == correct_participant_id:
                for signal in verdict.signal_breakdown:
                    if signal.score > 0.6:
                        # This signal was right — increase its weight
                        adj = app_state.weight_adjustments.get(signal.signal_name, 0)
                        app_state.weight_adjustments[signal.signal_name] = adj + 0.02
                    elif signal.score < 0.4:
                        # This signal was wrong — decrease its weight
                        adj = app_state.weight_adjustments.get(signal.signal_name, 0)
                        app_state.weight_adjustments[signal.signal_name] = adj - 0.01

    return {
        "status": "received",
        "feedback_count": len(app_state.feedback_log),
        "weight_adjustments": app_state.weight_adjustments,
    }


@app.get("/api/confidence-history")
async def get_confidence_history():
    """Get the confidence score history for charting."""
    return app_state.confidence_history


@app.post("/api/scenario/next-event")
async def next_event():
    """Process the next event in the current scenario."""
    if app_state.active_meeting is None or app_state.active_scenario_id is None:
        return JSONResponse(
            status_code=400,
            content={"error": "No active scenario. Start one first."},
        )

    scenario = app_state.simulator.get_scenario(app_state.active_scenario_id)

    if app_state.current_event_index >= len(scenario.events):
        return {"status": "complete", "message": "All events processed"}

    # Apply the next event
    event = scenario.events[app_state.current_event_index]
    app_state.active_meeting.apply_event(event)
    app_state.current_event_index += 1

    # Run analysis
    verdicts = app_state.engine.analyze(app_state.active_meeting)

    # Track confidence history
    _track_confidence(verdicts, app_state.current_event_index)

    # Prepare response
    result = _build_state_response(event, verdicts)

    # Broadcast to WebSocket clients
    await _broadcast(result)

    return result


@app.post("/api/scenario/play-all")
async def play_all():
    """Process all remaining events with delays for animation."""
    if app_state.active_meeting is None or app_state.active_scenario_id is None:
        return JSONResponse(
            status_code=400,
            content={"error": "No active scenario. Start one first."},
        )

    app_state.is_playing = True
    scenario = app_state.simulator.get_scenario(app_state.active_scenario_id)
    results = []

    while app_state.current_event_index < len(scenario.events) and app_state.is_playing:
        event = scenario.events[app_state.current_event_index]
        app_state.active_meeting.apply_event(event)
        app_state.current_event_index += 1

        verdicts = app_state.engine.analyze(app_state.active_meeting)
        result = _build_state_response(event, verdicts)
        results.append(result)

        # Track confidence history
        _track_confidence(verdicts, app_state.current_event_index)

        await _broadcast(result)
        await asyncio.sleep(0.8)  # delay between events for animation

    app_state.is_playing = False
    return {"status": "complete", "events_processed": len(results)}


@app.post("/api/scenario/stop")
async def stop_playback():
    """Stop auto-playback."""
    app_state.is_playing = False
    return {"status": "stopped"}


@app.get("/api/state")
async def get_state():
    """Get the current meeting state and verdicts."""
    if app_state.active_meeting is None:
        return {"status": "no_active_meeting"}

    return {
        "participants": {
            pid: {
                "id": p.id,
                "display_name": p.display_name,
                "is_webcam_on": p.is_webcam_on,
                "is_screen_sharing": p.is_screen_sharing,
                "is_speaking": p.is_speaking,
                "total_speaking_duration_sec": p.total_speaking_duration_sec,
                "speaking_segments": p.speaking_segments,
                "name_history": p.name_history,
            }
            for pid, p in app_state.active_meeting.participants.items()
        },
        "verdicts": [_verdict_to_dict(v) for v in app_state.active_meeting.verdicts],
        "events_processed": app_state.current_event_index,
        "transcript": [
            {
                "speaker": e.speaker_name,
                "text": e.text,
                "timestamp": e.timestamp.isoformat(),
            }
            for e in app_state.active_meeting.transcript
        ],
    }


# ── WebSocket ────────────────────────────────────────────────────────────

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    """WebSocket endpoint for real-time updates."""
    await ws.accept()
    app_state.connected_clients.append(ws)
    try:
        while True:
            # Keep connection alive, receive any control messages
            data = await ws.receive_text()
            if data == "ping":
                await ws.send_text(json.dumps({"type": "pong"}))
    except WebSocketDisconnect:
        app_state.connected_clients.remove(ws)


# ── Helpers ──────────────────────────────────────────────────────────────

def _build_state_response(event, verdicts: list[CandidateVerdict]) -> dict:
    """Build a response dict with event info and current verdicts."""
    return {
        "type": "update",
        "event": {
            "event_type": event.event_type.value,
            "participant_id": event.participant_id,
            "description": event.description or event.event_type.value,
            "data": event.data,
            "timestamp": event.timestamp.isoformat(),
        },
        "verdicts": [_verdict_to_dict(v) for v in verdicts],
        "events_processed": app_state.current_event_index,
        "total_events": len(
            app_state.simulator.get_scenario(app_state.active_scenario_id).events
        )
        if app_state.active_scenario_id is not None
        else 0,
        "participants": {
            pid: {
                "id": p.id,
                "display_name": p.display_name,
                "is_webcam_on": p.is_webcam_on,
                "is_screen_sharing": p.is_screen_sharing,
                "is_speaking": p.is_speaking,
                "total_speaking_duration_sec": round(p.total_speaking_duration_sec, 1),
                "name_history": p.name_history,
            }
            for pid, p in app_state.active_meeting.participants.items()
        }
        if app_state.active_meeting
        else {},
        "transcript": [
            {
                "speaker": e.speaker_name,
                "text": e.text,
                "timestamp": e.timestamp.isoformat(),
                "participant_id": e.participant_id,
            }
            for e in app_state.active_meeting.transcript
        ]
        if app_state.active_meeting
        else [],
        "confidence_history": app_state.confidence_history,
    }


def _verdict_to_dict(v: CandidateVerdict) -> dict:
    """Convert a CandidateVerdict to a serializable dict."""
    return {
        "participant_id": v.participant_id,
        "display_name": v.display_name,
        "confidence": round(v.confidence, 4),
        "confidence_pct": round(v.confidence * 100, 1),
        "is_predicted_candidate": v.is_predicted_candidate,
        "explanation": v.explanation,
        "signal_breakdown": [
            {
                "signal_name": s.signal_name,
                "score": round(s.score, 4),
                "score_pct": round(s.score * 100, 1),
                "weight": round(s.weight, 2),
                "reasoning": s.reasoning,
                "sub_signals": {k: round(v, 4) for k, v in s.sub_signals.items()},
            }
            for s in v.signal_breakdown
        ],
    }


def _track_confidence(verdicts: list[CandidateVerdict], event_index: int):
    """Track confidence scores over time for charting."""
    entry = {
        "event_index": event_index,
        "scores": {
            v.participant_id: {
                "display_name": v.display_name,
                "confidence": round(v.confidence, 4),
            }
            for v in verdicts
        },
    }
    app_state.confidence_history.append(entry)


async def _broadcast(data: dict):
    """Broadcast data to all connected WebSocket clients."""
    dead = []
    message = json.dumps(data, default=str)
    for ws in app_state.connected_clients:
        try:
            await ws.send_text(message)
        except Exception:
            dead.append(ws)
    for ws in dead:
        app_state.connected_clients.remove(ws)


# ── Run ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
