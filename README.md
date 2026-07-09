# 🔍 Sherlock — AI Candidate Identifier

**An AI-powered system that automatically identifies the interview candidate during a live meeting, using multi-signal fusion and real-time confidence scoring.**

Built for the [Sherlock Internship Challenge](https://sherlock.sh): design a system that reliably identifies the correct participant in an interview, even when names are wrong, missing, or ambiguous.

---

## 🎯 Problem

In real interview meetings, candidate identification is hard:

- Candidate joins as **"MacBook Pro"**
- Candidate uses a **nickname** ("Mike" instead of "Michael Johnson")
- Interviewer enters the **wrong candidate name** in metadata
- **Multiple interviewers + silent observers** make it unclear who's who
- Candidate **changes display name** mid-meeting

Sherlock solves this by combining **multiple weak signals** — name matching, behavioral analysis, and transcript cues — into a unified confidence score that updates in real time.

---

## 🏗️ Architecture

![Sherlock Architecture Diagram](docs/architecture_diagram.png)

```
┌─────────────────────────────────────────────────────────────────────┐
│                         MEETING INPUT                               │
│  Participant joins/leaves · Webcam · Speaking · Transcript · Names  │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────────┐
│                     MEETING STATE (MeetingState)                     │
│  Participants · Events · Transcript · External Metadata              │
│  Continuously updated as new events arrive                           │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
              ┌────────────────┼────────────────┐
              ▼                ▼                ▼
   ┌──────────────┐  ┌──────────────┐  ┌───────────────┐  ┌───────────────┐
   │ Name Signal  │  │  Behavior    │  │  Transcript   │  │ LLM Analysis  │
   │  (weight 35%)│  │   Signal     │  │    Signal     │  │  (weight 40%) │
   │              │  │  (weight 30%)│  │  (weight 35%) │  │               │
   │ • Fuzzy match│  │ • Join timing│  │ • Cue phrases │  │ • Semantic    │
   │ • Nicknames  │  │ • Webcam     │  │ • Questions   │  │   roles       │
   │ • Email match│  │ • Speaking % │  │ • Self-intro  │  │ • Context     │
   │ • Device name│  │ • Screen     │  │ • Word volume │  │ • Sarcasm     │
   │ • Interviewer│  │ • Elimination│  │ • Response    │  │ • Fallback    │
   │   elimination│  │              │  │   patterns    │  │   handling    │
   └──────┬───────┘  └──────┬───────┘  └───────┬───────┘  └───────┬───────┘
          │                 │                   │                 │
          └─────────────────┴───────────────────┴─────────────────┘
                           ▼
        ┌──────────────────────────────────────┐
        │        FUSION ENGINE                  │
        │  Weighted average → Calibration →     │
        │  Normalization → Candidate Selection  │
        │  + Natural Language Explanation        │
        └──────────────────┬───────────────────┘
                           ▼
        ┌──────────────────────────────────────┐
        │        CANDIDATE VERDICT              │
        │  Per-participant confidence (0-100%)  │
        │  Signal breakdown + Reasoning         │
        │  ✓ CANDIDATE badge on top match       │
        └──────────────────────────────────────┘
```

### Signal Analyzers

| Signal | Weight | What It Analyzes | Key Techniques |
|--------|--------|-----------------|----------------|
| **Name Match** | 35% | Display names, emails vs. known metadata | Fuzzy matching (rapidfuzz), nickname expansion, device name detection, interviewer elimination |
| **Behavior** | 30% | Join timing, webcam, speaking, screen share | Heuristic scoring of behavioral patterns typical of candidates vs. interviewers vs. observers |
| **Transcript (Heuristic)** | 35% | What participants say | Candidate/interviewer phrase detection, question asymmetry, self-introduction parsing |
| **LLM Analysis** | 40% | Semantic meaning of the transcript | Uses Groq (LLaMA 3) to analyze conversational roles, context, and intent. Graceful fallback if API is unavailable. |

### Fusion Pipeline

1. **Collect** — Each signal analyzer scores every participant independently
2. **Fuse** — Weighted average of all signal scores per participant
3. **Calibrate** — Pull extreme scores toward center when evidence is thin (prevents overconfidence)
4. **Normalize** — Stretch scores to increase contrast between participants
5. **Select** — Top-scoring participant marked as candidate (with confidence thresholds)
6. **Explain** — Generate natural language reasoning from signal evidence

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- pip

### Setup

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/sherlock.git
cd sherlock

# Create virtual environment
python -m venv venv

# Activate it
# On macOS/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# (Optional) Copy and configure .env for LLM features
cp .env.example .env
# Edit .env with your Groq API key if you want LLM-enhanced analysis
```

### Run

```bash
# Start the server
python app.py

# Open the dashboard
# → http://localhost:8000
```

### Run Tests

```bash
# Run all 29 tests
python -m pytest tests/ -v
```

---

## 🖥️ Demo Walkthrough

The dashboard provides a **real-time interactive demo** with 6 pre-built scenarios:

| # | Scenario | Difficulty | Challenge |
|---|----------|------------|-----------|
| 1 | Normal Interview | 🟢 Easy | Name matches perfectly |
| 2 | Nickname Candidate | 🟡 Medium | "Mike J" vs "Michael Johnson" |
| 3 | Device Name Join | 🔴 Hard | Candidate joins as "MacBook Pro" |
| 4 | Wrong Metadata | 🔴 Hard | Metadata says "Robert Chen", real candidate is "Lisa Chen" |
| 5 | Multi-Interviewer + Observers | 🔴 Nightmare | 5 participants: 2 interviewers, 2 observers, 1 candidate |
| 6 | Name Change Mid-Meeting | 🔴 Hard | "jlee_laptop" → "Jessica Lee" |

**How to use:**
1. Select a scenario from the left sidebar
2. Click **▶ Play All** to watch events unfold in real time
3. Or click **Step** to process events one by one
4. Watch confidence scores update live in the center panel
5. Read the AI reasoning on the right panel

---

## 🧠 Approach & Design Decisions

### Why Multi-Signal Fusion?

No single signal is reliable enough on its own:
- **Names** can be wrong, nicknames, or device names
- **Behavior** patterns vary per interview format
- **Transcript** may not be available early in the meeting

By combining multiple weak signals with calibrated weights, the system achieves **robust identification even when individual signals are unreliable**.

### Why Bayesian-Inspired Scoring?

The fusion engine treats each signal as **independent evidence** updating a belief about candidate likelihood. This approach:
- Handles missing signals gracefully (falls back to priors)
- Prevents any single signal from dominating
- Naturally accommodates uncertainty

### Why Confidence Calibration?

Raw weighted averages can produce overconfident scores with limited evidence. The calibration step:
- Pulls scores toward 0.5 (maximum uncertainty) when few signals are available
- Allows high confidence only when multiple signals agree
- Prevents false positives in ambiguous situations

### Key Design Choices

1. **Extensible signal architecture** — Adding a new signal (e.g., face recognition) only requires implementing `BaseSignal.analyze()`
2. **Event-driven state machine** — MeetingState updates incrementally as events arrive, enabling real-time processing
3. **Explanation-first** — Every verdict includes human-readable reasoning, not just a number
4. **Graceful degradation** — System produces reasonable scores even with zero metadata

---

## 📋 Assumptions

1. **Speaker-attributed transcript** is available (the transcript tags which participant said what)
2. **Participant metadata** (display name, join/leave, webcam, screen share) is observable
3. **External metadata** (candidate name, email, interviewer names) may be **incomplete or incorrect**
4. **One candidate per meeting** — the system identifies exactly one candidate
5. **Real-time processing** — events arrive sequentially and the system processes them incrementally
6. **English-language transcripts** — keyword patterns are English-only in this prototype

---

## 📁 Project Structure

```
sherlock/
├── app.py                    # FastAPI application (REST + WebSocket + Dashboard)
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variable template
├── .gitignore
│
├── models/
│   └── data_models.py        # Pydantic models (Participant, Event, Signal, Verdict, State)
│
├── signals/
│   ├── base_signal.py        # Abstract base class for all analyzers
│   ├── name_signal.py        # Name/email fuzzy matching analyzer
│   ├── behavior_signal.py    # Behavioral pattern analyzer
│   ├── transcript_signal.py  # Transcript content analyzer
│   └── llm_transcript_signal.py # Groq LLaMA 3 semantic analyzer
│
├── engine/
│   └── fusion_engine.py      # Multi-signal fusion + calibration + explanation
│
├── simulator/
│   └── simulator.py          # 6 pre-built meeting scenarios for demo & testing
│
├── templates/
│   └── dashboard.html        # Real-time web dashboard (HTML/CSS/JS)
│
├── tests/
│   ├── test_signals.py       # 29 unit + integration tests
│   └── smoke_test.py         # Quick API smoke test
│
├── EVALUATION.md             # Testing, edge cases, accuracy, limitations
└── README.md                 # This file
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Backend | Python 3.11, FastAPI, Uvicorn |
| Data Models | Pydantic v2 |
| LLM Integration | Groq API (LLaMA 3 70B) |
| Fuzzy Matching | rapidfuzz (Jaro-Winkler, token sort, WRatio) |
| Real-time | WebSockets |
| Frontend | Vanilla HTML/CSS/JS + Canvas API for charts |
| Templates | Jinja2 |
| Testing | pytest (29 tests) |

---

## 🔮 Future Improvements

1. **Face recognition signal** — Match webcam feed against a candidate photo
2. **Voice biometrics signal** — Verify identity via voice fingerprint
3. **Database persistence** — Save feedback and weight adjustments to a database instead of in-memory
4. **Multi-language support** — Extend transcript patterns beyond English
5. **Production hardening** — Rate limiting, authentication, horizontal scaling

---

## 📄 License

MIT

---

Built with ❤️ for the Sherlock Internship Challenge
