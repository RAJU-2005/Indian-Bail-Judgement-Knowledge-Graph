"""
Relationship Processing & Subject-Predicate-Object Extraction (Stage 5)
Implements legal predicate schemas, regex pattern extractors, directionality,
and sentence-level triple extraction with evidence provenance.
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import pandas as pd


# Legal Predicate Schema
PREDICATE_SCHEMA = [
    {"predicate": "petitioner_in", "domain": "PETITIONER", "range": "CASE", "description": "Accused / Applicant seeking bail"},
    {"predicate": "respondent_in", "domain": "RESPONDENT", "range": "CASE", "description": "Opposing party (State/Prosecution)"},
    {"predicate": "presided_by", "domain": "CASE", "range": "JUDGE", "description": "Judicial authority deciding bail"},
    {"predicate": "charged_with", "domain": "PETITIONER", "range": "OFFENSE", "description": "Substantive statutory offenses"},
    {"predicate": "applied_for_bail_under", "domain": "PETITIONER", "range": "PROVISION", "description": "Procedural bail section invoked"},
    {"predicate": "bail_status", "domain": "CASE", "range": "OUTCOME", "description": "Final judicial bail determination"},
    {"predicate": "precedent_cited", "domain": "CASE", "range": "CASE_CITATION", "description": "Binding or persuasive judicial authority"}
]

# Core extraction patterns
PATTERNS_REL = {
    "charged_with": re.compile(
        r'\b(?:under\s+Section|u/s|punishable\s+under|alleged\s+to\s+have\s+committed|charged\s+under|registered\s+for)\s+([0-9]{1,3}[A-Z]?(?:\s*,\s*[0-9]{1,3}[A-Z]?)*\s*(?:IPC|NDPS|Cr\.?P\.?C\.?|Act)?)',
        re.I
    ),
    "applied_for_bail_under": re.compile(
        r'\b(?:application\s+under\s+Section|petition\s+under|bail\s+under\s+Section|u/s)\s+(437|438|439)(?:\([0-9]+\))?',
        re.I
    ),
    "bail_granted": re.compile(
        r'\b(?:bail\s+is\s+granted|admitted\s+to\s+bail|enlarged\s+on\s+bail|released\s+on\s+bail|allowed|prayer\s+for\s+bail\s+is\s+accepted)\b',
        re.I
    ),
    "bail_rejected": re.compile(
        r'\b(?:bail\s+is\s+rejected|bail\s+is\s+dismissed|plea\s+is\s+rejected|prayer\s+is\s+declined|not\s+inclined\s+to\s+grant\s+bail|rejected|dismissed)\b',
        re.I
    ),
    "precedent_cited": re.compile(
        r'\b(?:reported\s+in|decision\s+in|relied\s+upon|judgment\s+in)\s+([A-Z][a-zA-Z\s]+(?:v\.|versus)\s+[A-Z][a-zA-Z\s]+)',
        re.I
    )
}


def extract_relationships_from_sentence(
    sent_rec: Dict[str, Any],
    doc_entities: Optional[List[Dict[str, Any]]] = None
) -> List[Dict[str, Any]]:
    """
    Extract SPO triples from an individual sentence with confidence and evidence.
    
    Args:
        sent_rec: Dictionary containing 'doc_id', 'sentence_id', 'text', and optionally 'page_num'
        doc_entities: Optional list of entity mentions in the document
        
    Returns:
        List of extracted relationship triple dicts
    """
    text = sent_rec.get("text", "")
    doc_id = sent_rec.get("doc_id", "UNKNOWN_DOC")
    sent_id = sent_rec.get("sentence_id", "S_000000")
    triples = []

    # 1. Bail Outcome Status
    if PATTERNS_REL["bail_rejected"].search(text):
        triples.append({
            "doc_id": doc_id,
            "sentence_id": sent_id,
            "subject": doc_id,
            "predicate": "bail_status",
            "object": "REJECTED",
            "confidence": 0.95,
            "negated": True,
            "evidence_sentence": text
        })
    elif PATTERNS_REL["bail_granted"].search(text):
        triples.append({
            "doc_id": doc_id,
            "sentence_id": sent_id,
            "subject": doc_id,
            "predicate": "bail_status",
            "object": "GRANTED",
            "confidence": 0.95,
            "negated": False,
            "evidence_sentence": text
        })

    # 2. Applied for bail under procedural provision
    bail_match = PATTERNS_REL["applied_for_bail_under"].search(text)
    if bail_match:
        sec = f"Section {bail_match.group(1)} Cr.P.C."
        triples.append({
            "doc_id": doc_id,
            "sentence_id": sent_id,
            "subject": doc_id,
            "predicate": "applied_for_bail_under",
            "object": sec,
            "confidence": 0.92,
            "negated": False,
            "evidence_sentence": text
        })

    # 3. Charged with substantive offense
    charge_match = PATTERNS_REL["charged_with"].search(text)
    if charge_match:
        chg = charge_match.group(1).strip()
        if len(chg) > 2:
            triples.append({
                "doc_id": doc_id,
                "sentence_id": sent_id,
                "subject": doc_id,
                "predicate": "charged_with",
                "object": chg[:40],
                "confidence": 0.88,
                "negated": False,
                "evidence_sentence": text
            })

    # 4. Precedent Citation
    prec_match = PATTERNS_REL["precedent_cited"].search(text)
    if prec_match:
        prec = prec_match.group(1).strip()
        triples.append({
            "doc_id": doc_id,
            "sentence_id": sent_id,
            "subject": doc_id,
            "predicate": "precedent_cited",
            "object": prec[:50],
            "confidence": 0.89,
            "negated": False,
            "evidence_sentence": text
        })

    return triples


def extract_corpus_relationships(sentences: List[Dict[str, Any]]) -> pd.DataFrame:
    """Extract relationships across an entire corpus of sentences."""
    all_triples = []
    for s in sentences:
        t_list = extract_relationships_from_sentence(s)
        all_triples.extend(t_list)
        
    df = pd.DataFrame(all_triples)
    if not df.empty:
        df["triple_id"] = [f"TRIP_{i+1:06d}" for i in range(len(df))]
    return df
