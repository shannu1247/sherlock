"""
Sherlock — Name Signal Analyzer

Analyzes participant display names and emails against known metadata
(candidate name, candidate email, interviewer names) to produce a
matching score.

Techniques:
  - Exact match
  - Fuzzy string matching (Jaro-Winkler, token sort ratio)
  - Email-to-name extraction
  - Device name detection ("MacBook Pro", "iPhone", etc.)
  - Nickname / abbreviation handling
  - Known interviewer elimination
"""

from __future__ import annotations

import re
from rapidfuzz import fuzz

from models.data_models import MeetingState, SignalScore
from signals.base_signal import BaseSignal


# Common device names that indicate the participant didn't set a real name
DEVICE_NAME_PATTERNS = [
    r"(?i)macbook",
    r"(?i)iphone",
    r"(?i)ipad",
    r"(?i)android",
    r"(?i)samsung",
    r"(?i)pixel",
    r"(?i)windows",
    r"(?i)desktop",
    r"(?i)laptop",
    r"(?i)guest",
    r"(?i)user[\s\-_]?\d*",
    r"(?i)participant[\s\-_]?\d*",
    r"(?i)unknown",
]

# Common nickname mappings (extensible)
NICKNAME_MAP: dict[str, list[str]] = {
    "mike": ["michael"],
    "michael": ["mike"],
    "joe": ["joseph"],
    "joseph": ["joe"],
    "bob": ["robert"],
    "robert": ["bob", "rob"],
    "rob": ["robert"],
    "bill": ["william"],
    "william": ["will", "bill"],
    "will": ["william"],
    "dave": ["david"],
    "david": ["dave"],
    "dan": ["daniel"],
    "daniel": ["dan"],
    "jim": ["james"],
    "james": ["jim", "jimmy"],
    "jimmy": ["james"],
    "sam": ["samuel", "samantha"],
    "samuel": ["sam"],
    "samantha": ["sam"],
    "tom": ["thomas"],
    "thomas": ["tom"],
    "alex": ["alexander", "alexandra"],
    "alexander": ["alex"],
    "alexandra": ["alex"],
    "nick": ["nicholas"],
    "nicholas": ["nick"],
    "chris": ["christopher", "christine", "christina"],
    "christopher": ["chris"],
    "matt": ["matthew"],
    "matthew": ["matt"],
    "jon": ["jonathan", "john"],
    "john": ["jon", "johnny"],
    "jonathan": ["jon"],
    "liz": ["elizabeth"],
    "elizabeth": ["liz", "beth"],
    "beth": ["elizabeth"],
    "jen": ["jennifer"],
    "jennifer": ["jen", "jenny"],
    "jenny": ["jennifer"],
    "steve": ["steven", "stephen"],
    "steven": ["steve"],
    "stephen": ["steve"],
    "andy": ["andrew"],
    "andrew": ["andy"],
    "tony": ["anthony"],
    "anthony": ["tony"],
    "pat": ["patrick", "patricia"],
    "patrick": ["pat"],
    "patricia": ["pat"],
    "rick": ["richard"],
    "richard": ["rick", "rich", "dick"],
    "ed": ["edward", "edwin"],
    "edward": ["ed"],
    "kate": ["katherine", "catherine"],
    "katherine": ["kate", "kathy"],
    "catherine": ["kate", "cathy"],
    "meg": ["megan", "margaret"],
    "megan": ["meg"],
    "margaret": ["meg", "maggie"],
    "ben": ["benjamin"],
    "benjamin": ["ben"],
}


class NameSignal(BaseSignal):
    """
    Analyzes display names / emails to match against known candidate info.
    
    Produces high scores for participants whose names match the expected
    candidate, low scores for known interviewers, and neutral scores for
    unrecognized names.
    """

    name = "name_match"
    weight = 0.35  # strong but not dominant — names can be wrong

    def analyze(self, state: MeetingState) -> list[SignalScore]:
        scores: list[SignalScore] = []
        meta = state.metadata

        for pid, participant in state.participants.items():
            sub_signals: dict[str, float] = {}
            reasons: list[str] = []

            # ── 1. Check if it's a device name ──────────────────────
            is_device = self._is_device_name(participant.display_name)
            sub_signals["is_device_name"] = 1.0 if is_device else 0.0
            if is_device:
                reasons.append(
                    f"Display name '{participant.display_name}' looks like a device name"
                )

            # ── 2. Match against candidate name ─────────────────────
            candidate_name_score = 0.0
            if meta.candidate_name:
                # Check all names in history (handles name changes)
                best_match = 0.0
                best_name = participant.display_name
                for name in participant.name_history + [participant.display_name]:
                    match = self._fuzzy_name_match(name, meta.candidate_name)
                    if match > best_match:
                        best_match = match
                        best_name = name
                candidate_name_score = best_match
                sub_signals["candidate_name_match"] = candidate_name_score
                if candidate_name_score > 0.7:
                    reasons.append(
                        f"Name '{best_name}' closely matches expected candidate "
                        f"'{meta.candidate_name}' (score: {candidate_name_score:.0%})"
                    )
                elif candidate_name_score > 0.4:
                    reasons.append(
                        f"Name '{best_name}' partially matches candidate "
                        f"'{meta.candidate_name}' (score: {candidate_name_score:.0%})"
                    )

            # ── 3. Match against candidate email ─────────────────────
            email_score = 0.0
            if meta.candidate_email and participant.email:
                email_score = 1.0 if participant.email.lower() == meta.candidate_email.lower() else 0.0
                sub_signals["email_match"] = email_score
                if email_score > 0:
                    reasons.append("Email matches expected candidate email")

            # Also try to extract a name from the email
            if meta.candidate_email and not meta.candidate_name:
                extracted = self._extract_name_from_email(meta.candidate_email)
                if extracted:
                    name_from_email_score = self._fuzzy_name_match(
                        participant.display_name, extracted
                    )
                    sub_signals["email_name_match"] = name_from_email_score
                    if name_from_email_score > 0.6:
                        reasons.append(
                            f"Name matches name extracted from candidate email "
                            f"('{extracted}', score: {name_from_email_score:.0%})"
                        )

            # ── 4. Check against interviewer names ───────────────────
            interviewer_score = 0.0
            if meta.interviewer_names:
                for iname in meta.interviewer_names:
                    match = self._fuzzy_name_match(participant.display_name, iname)
                    interviewer_score = max(interviewer_score, match)
                sub_signals["interviewer_match"] = interviewer_score
                if interviewer_score > 0.7:
                    reasons.append(
                        f"Name matches known interviewer (score: {interviewer_score:.0%}) → likely NOT the candidate"
                    )

            # ── 5. Compute final score ───────────────────────────────
            # Higher score = more likely to be the candidate
            final_score = self._compute_final(
                candidate_name_score=candidate_name_score,
                email_score=email_score,
                interviewer_score=interviewer_score,
                is_device=is_device,
            )

            if not reasons:
                reasons.append("No strong name-based evidence found")

            scores.append(
                self._make_score(
                    participant_id=pid,
                    score=final_score,
                    reasoning="; ".join(reasons),
                    sub_signals=sub_signals,
                )
            )

        return scores

    # ── Private helpers ──────────────────────────────────────────────────

    def _is_device_name(self, name: str) -> bool:
        """Check if the display name looks like a device name."""
        for pattern in DEVICE_NAME_PATTERNS:
            if re.search(pattern, name):
                return True
        return False

    def _fuzzy_name_match(self, name1: str, name2: str) -> float:
        """
        Compute a fuzzy similarity score between two names.
        Combines multiple fuzzy matching strategies and returns
        a score in [0, 1].
        """
        if not name1 or not name2:
            return 0.0

        n1 = name1.strip().lower()
        n2 = name2.strip().lower()

        # Exact match
        if n1 == n2:
            return 1.0

        # Token sort ratio (handles "John Smith" vs "Smith, John")
        token_sort = fuzz.token_sort_ratio(n1, n2) / 100.0

        # Partial ratio (handles substrings)
        partial = fuzz.partial_ratio(n1, n2) / 100.0

        # Jaro-Winkler similarity (good for short names with typos)
        # rapidfuzz uses 0-100 scale
        jaro = fuzz.WRatio(n1, n2) / 100.0

        # Nickname expansion
        nickname_bonus = self._nickname_match(n1, n2)

        # Weighted combination
        raw_score = max(
            token_sort * 0.95,      # token sort is very reliable
            partial * 0.85,          # partial is good but can overcount
            jaro * 0.90,            # WRatio is a good all-rounder
            nickname_bonus,          # nickname match is a direct hit
        )

        return min(1.0, raw_score)

    def _nickname_match(self, name1: str, name2: str) -> float:
        """Check if one name is a known nickname of the other."""
        tokens1 = name1.lower().split()
        tokens2 = name2.lower().split()

        for t1 in tokens1:
            expansions = NICKNAME_MAP.get(t1, [])
            for t2 in tokens2:
                if t2 in expansions:
                    return 0.85  # strong signal but not 100% certain
                t2_expansions = NICKNAME_MAP.get(t2, [])
                if t1 in t2_expansions:
                    return 0.85

        return 0.0

    def _extract_name_from_email(self, email: str) -> str | None:
        """Extract a probable name from an email address."""
        local = email.split("@")[0]
        # Replace common separators with spaces
        name = re.sub(r"[._\-+]", " ", local)
        # Remove trailing numbers
        name = re.sub(r"\d+$", "", name)
        parts = name.strip().split()
        if len(parts) >= 2:
            return " ".join(parts).title()
        elif len(parts) == 1 and len(parts[0]) > 2:
            return parts[0].title()
        return None

    def _compute_final(
        self,
        candidate_name_score: float,
        email_score: float,
        interviewer_score: float,
        is_device: bool,
    ) -> float:
        """
        Combine sub-signals into a single candidate-likelihood score.
        
        Logic:
          - Email match is the strongest positive signal
          - High interviewer match is a strong NEGATIVE signal
          - Device names are weak negatives (candidate MIGHT use a device name)
          - Candidate name match is a strong positive
        """
        # Start with candidate name match as baseline
        score = candidate_name_score * 0.8

        # Email match is definitive
        if email_score > 0.9:
            score = max(score, 0.95)

        # Known interviewer → suppress
        if interviewer_score > 0.7:
            score = min(score, 0.15)  # could still be candidate if name is wrong

        # Device name → slight negative (but not zero — candidate might join as "MacBook Pro")
        if is_device:
            score = max(0.25, score * 0.5)  # keep 0.25 baseline — could be the candidate

        # If we have NO positive signals, return neutral
        if candidate_name_score < 0.2 and email_score < 0.1 and interviewer_score < 0.3:
            if is_device:
                return 0.25  # device name, no match → slight candidate lean
            return 0.4  # unknown name → could be anyone

        return max(0.0, min(1.0, score))
