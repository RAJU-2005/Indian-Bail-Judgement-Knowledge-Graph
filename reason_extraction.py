"""
Grounded Legal Bail Reason Extraction & Attribution (Stage 5 Extension)
Extracts 12 bail ground categories, determines judicial vs party attribution,
evaluates court stance polarity, and forms evidence-grounded reason triples.
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import pandas as pd


REASON_PATTERNS = {
    "INVESTIGATION_COMPLETE_CHARGE_SHEET_FILED": {
        "regex": re.compile(
            r'\b(?:investigation\s+(?:is\s+)?completed?|charge-?sheet\s+(?:has\s+been\s+)?filed|challan\s+(?:already\s+)?stands\s+filed)\b',
            re.I
        ),
        "ngram": "investigation is complete and chargesheet filed",
        "description": "Investigation completed and final report submitted."
    },
    "PERIOD_OF_CUSTODY_PROLONGED": {
        "regex": re.compile(
            r'\b(?:in\s+custody\s+since|period\s+of\s+(?:custody|incarceration|detention)|undergone\s+custody|behind\s+the\s+bars\s+for)\b',
            re.I
        ),
        "ngram": "period of prolonged custody",
        "description": "Substantial pre-trial custody undergone by applicant."
    },
    "PARITY_WITH_CO_ACCUSED": {
        "regex": re.compile(
            r'\b(?:principle\s+of\s+parity|ground\s+of\s+parity|co-accused\s+(?:has\s+been\s+)?granted\s+bail|similarly\s+situated\s+co-accused)\b',
            re.I
        ),
        "ngram": "ground of parity with co-accused",
        "description": "Applicant entitled to bail on ground of parity."
    },
    "NO_FLIGHT_RISK": {
        "regex": re.compile(
            r'\b(?:not\s+likely\s+to\s+abscond|no\s+flight\s+risk|deep\s+roots\s+in\s+(?:the\s+)?society|available\s+for\s+trial)\b',
            re.I
        ),
        "ngram": "not likely to abscond",
        "description": "No reasonable apprehension of applicant fleeing justice."
    },
    "PRIMA_FACIE_CASE_WEAK": {
        "regex": re.compile(
            r'\b(?:no\s+prima\s+facie\s+case|prima\s+facie\s+case\s+is\s+not|doubtful\s+veracity|discrepancies\s+in\s+prosecution)\b',
            re.I
        ),
        "ngram": "weak prima facie case",
        "description": "Lack of strong prima facie evidence on record."
    },
    "NO_WITNESS_TAMPERING_EVIDENCE": {
        "regex": re.compile(
            r'\b(?:no\s+tampering\s+with\s+evidence|not\s+in\s+a\s+position\s+to\s+influence\s+witnesses|no\s+apprehension\s+of\s+witness\s+tampering)\b',
            re.I
        ),
        "ngram": "no evidence of tampering with witnesses",
        "description": "Absence of evidence indicating witness or evidence tampering."
    },
    "GRAVITY_OF_OFFENCE_HEINOUS": {
        "regex": re.compile(
            r'\b(?:nature\s+and\s+gravity\s+of\s+(?:the\s+)?accusations?|heinous\s+nature\s+of\s+(?:the\s+)?crime|serious\s+allegations|grave\s+offence)\b',
            re.I
        ),
        "ngram": "nature and gravity of accusations",
        "description": "Severity and gravity of alleged crime weighing against liberty."
    },
    "HEALTH_OR_MEDICAL_GROUND": {
        "regex": re.compile(
            r'\b(?:medical\s+grounds?|health\s+condition|suffering\s+from\s+serious\s+ailment|infirmity|medical\s+treatment)\b',
            re.I
        ),
        "ngram": "serious medical condition",
        "description": "Compassionate ground of acute medical illness."
    },
    "DELAY_IN_TRIAL": {
        "regex": re.compile(
            r'\b(?:delay\s+in\s+(?:the\s+)?trial|trial\s+is\s+not\s+likely\s+to\s+conclude|protracted\s+trial|examination\s+of\s+witnesses\s+pending)\b',
            re.I
        ),
        "ngram": "unreasonable delay in trial",
        "description": "Trial unlikely to conclude within reasonable time."
    },
    "CLEAN_CRIMINAL_ANTECEDENTS": {
        "regex": re.compile(
            r'\b(?:no\s+criminal\s+antecedents?|previous\s+conviction|clean\s+antecedents?|first\s+time\s+offender)\b',
            re.I
        ),
        "ngram": "clean criminal record",
        "description": "Absence of prior criminal history."
    },
    "CUSTODIAL_INTERROGATION_NOT_REQUIRED": {
        "regex": re.compile(
            r'\b(?:custodial\s+interrogation\s+is\s+not\s+required|no\s+further\s+recovery|interrogation\s+in\s+custody\s+not\s+warranted)\b',
            re.I
        ),
        "ngram": "custodial interrogation not required",
        "description": "Custodial questioning is no longer necessary."
    },
    "SPECIAL_STATUTORY_BAR_NDPS_UAPA": {
        "regex": re.compile(
            r'\b(?:section\s+37\s+ndps|section\s+43d\(5\)\s+uapa|twin\s+conditions\s+satisfied|commercial\s+quantity)\b',
            re.I
        ),
        "ngram": "statutory twin conditions under special act",
        "description": "Mandatory statutory restrictions under special enactments."
    }
}

PATTERNS_ATTRIBUTION = {
    "PROSECUTION_ARGUMENT": re.compile(
        r'\b(?:learned\s+app|learned\s+public\s+prosecutor|state\s+opposed|counsel\s+for\s+the\s+state\s+submits|prosecution\s+contended)\b',
        re.I
    ),
    "DEFENCE_ARGUMENT": re.compile(
        r'\b(?:learned\s+(?:counsel|advocate)\s+for\s+(?:the\s+)?(?:applicant|petitioner|accused)(?:\s+submits|\s+argued)?|on\s+behalf\s+of\s+accused\s+it\s+is\s+argued)\b',
        re.I
    ),

    "JUDICIAL_FINDING": re.compile(
        r'\b(?:this\s+court\s+is\s+of\s+the\s+opinion|in\s+view\s+of\s+the\s+above|considering\s+the\s+totality|held\s+that|we\s+find\s+that)\b',
        re.I
    )
}

BAIL_FAVORABLE_CATEGORIES = {
    "INVESTIGATION_COMPLETE_CHARGE_SHEET_FILED",
    "PERIOD_OF_CUSTODY_PROLONGED",
    "PARITY_WITH_CO_ACCUSED",
    "NO_FLIGHT_RISK",
    "PRIMA_FACIE_CASE_WEAK",
    "NO_WITNESS_TAMPERING_EVIDENCE",
    "HEALTH_OR_MEDICAL_GROUND",
    "DELAY_IN_TRIAL",
    "CLEAN_CRIMINAL_ANTECEDENTS",
    "CUSTODIAL_INTERROGATION_NOT_REQUIRED"
}


def determine_attribution(text: str) -> str:
    """Classify the attribution of a sentence to Prosecution, Defence, or Judicial Finding."""
    for attr, pat in PATTERNS_ATTRIBUTION.items():
        if pat.search(text):
            return attr
    return "COURT_OBSERVATION"


def determine_stance(category: str, outcome: str, attribution: str) -> str:
    """Determine whether the identified reason supports or weighs against the final outcome."""
    norm_outcome = outcome.upper()
    if norm_outcome == "GRANTED":
        if category in BAIL_FAVORABLE_CATEGORIES:
            return "SUPPORTS_OUTCOME"
        else:
            return "WEIGHS_AGAINST_OUTCOME"
    elif norm_outcome == "REJECTED":
        if category in BAIL_FAVORABLE_CATEGORIES:
            return "WEIGHS_AGAINST_OUTCOME"
        else:
            return "SUPPORTS_OUTCOME"
    return "NEUTRAL_OR_CONTEXTUAL"


def extract_reasons_from_sentence(
    sent_rec: Dict[str, Any],
    doc_outcome: str = "GRANTED"
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Extract grounded bail reason entities and their corresponding knowledge graph triples.
    
    Returns:
        (reason_records, reason_triples)
    """
    text = sent_rec.get("text", "")
    doc_id = sent_rec.get("doc_id", "UNKNOWN_DOC")
    sent_id = sent_rec.get("sentence_id", "S_000000")
    page_no = sent_rec.get("page_num", 1)
    
    records = []
    triples = []
    
    for cat, info in REASON_PATTERNS.items():
        if info["regex"].search(text):
            attr = determine_attribution(text)
            stance = determine_stance(cat, doc_outcome, attr)
            
            records.append({
                "doc_id": doc_id,
                "sentence_id": sent_id,
                "page_number": page_no,
                "reason_category": cat,
                "reason_description": info["description"],
                "supporting_sentence": text.strip(),
                "attribution": attr,
                "court_stance": stance,
                "confidence": 0.91
            })
            
            triples.append({
                "doc_id": doc_id,
                "sentence_id": sent_id,
                "subject": doc_id,
                "predicate": "has_reason",
                "object": cat,
                "confidence": 0.91,
                "evidence_sentence": text.strip()
            })
            
    return records, triples
