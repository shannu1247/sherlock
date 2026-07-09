"""Quick smoke test -- verify all imports and run a scenario."""
import sys
import os
os.environ["PYTHONIOENCODING"] = "utf-8"
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, ".")

from models.data_models import *
from signals.name_signal import NameSignal
from signals.behavior_signal import BehaviorSignal
from signals.transcript_signal import TranscriptSignal
from engine.fusion_engine import FusionEngine
from simulator.simulator import MeetingSimulator

print("[OK] All imports OK")

sim = MeetingSimulator()
engine = FusionEngine()

print(f"\nScenarios: {len(sim.scenarios)}")
for s in sim.get_scenario_list():
    print(f"  {s['id']}: {s['name']} ({s['difficulty']})")

# Run scenario 0 (Normal Interview) end-to-end
print("\n--- Running Scenario 0: Normal Interview ---")
state = sim.create_meeting_state(0)
state = sim.play_events(state, 0)
verdicts = engine.analyze(state)

print(f"\nParticipants: {len(state.participants)}")
print(f"Events processed: {len(state.events)}")
print(f"Transcript entries: {len(state.transcript)}")

print("\n--- Verdicts ---")
for v in verdicts:
    tag = " << CANDIDATE" if v.is_predicted_candidate else ""
    print(f"  {v.display_name}: {v.confidence:.1%}{tag}")
    for s in v.signal_breakdown:
        print(f"    {s.signal_name}: {s.score:.1%} -- {s.reasoning[:80]}")

# Run ALL scenarios
print("\n\n=== Running All Scenarios ===")
for scenario_info in sim.get_scenario_list():
    sid = scenario_info["id"]
    state = sim.create_meeting_state(sid)
    state = sim.play_events(state, sid)
    verdicts = engine.analyze(state)
    
    predicted = next((v for v in verdicts if v.is_predicted_candidate), None)
    if predicted:
        print(f"  [OK] {scenario_info['name']:30s} -> {predicted.display_name} ({predicted.confidence:.1%})")
    else:
        print(f"  [!!] {scenario_info['name']:30s} -> No candidate identified")

print("\n[OK] All scenarios completed!")
