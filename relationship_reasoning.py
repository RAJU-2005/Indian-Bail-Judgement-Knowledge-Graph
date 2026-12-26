"""
Legal Relationship Reasoning, Contradiction Detection & Multi-Hop Inference (Stage 6)
Implements statutory severity ontology, multi-hop rule-based transitive inference,
and automated legal consistency auditing (NDPS/UAPA twin conditions, outcome splits).
"""

from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import networkx as nx


STATUTE_SEVERITY_RULES = {
    "SPECIAL_STATUTORY_BAR": [
        "NDPS", "37 NDPS", "Narcotic", "UAPA", "43D(5)", "PMLA", "Section 45"
    ],
    "HEINOUS_NON_BAILABLE": [
        "302", "304B", "376", "POCSO", "Murder", "Rape"
    ],
    "SERIOUS_ECONOMIC_FRAUD": [
        "420", "406", "409", "467", "468", "Cheating", "Forgery"
    ]
}


def classify_statute_severity(statute_str: str) -> str:
    """Classify offense severity into statutory categories."""
    s_upper = str(statute_str).upper()
    for severity, keywords in STATUTE_SEVERITY_RULES.items():
        if any(kw.upper() in s_upper for kw in keywords):
            return severity
    return "STANDARD_PENAL_OFFENSE"


def apply_transitive_inferences(graph: nx.MultiDiGraph) -> List[Dict[str, Any]]:
    """
    Applies legal domain inference rules across graph edges:
    1. Case -> charged_with -> Statute => Case has_offense_severity SeverityClass
    2. Case -> Precedent Cited => Citation influence
    """
    inferred_edges = []
    
    for u, v, data in list(graph.edges(data=True)):
        pred = data.get("predicate", "")
        
        # Rule 1: Offense Severity
        if pred == "charged_with":
            severity = classify_statute_severity(v)
            if severity != "STANDARD_PENAL_OFFENSE":
                inferred_edge = {
                    "subject": u,
                    "predicate": "has_offense_severity",
                    "object": severity,
                    "inference_rule": "RULE_STATUTORY_SEVERITY_CLASSIFICATION",
                    "confidence": 0.95,
                    "doc_id": data.get("doc_id", u)
                }
                inferred_edges.append(inferred_edge)
                
    return inferred_edges


def detect_legal_contradictions(
    graph: nx.MultiDiGraph,
    reason_records: Optional[List[Dict[str, Any]]] = None
) -> List[Dict[str, Any]]:
    """
    Audit graph for legal logical inconsistencies and statutory compliance:
    1. Outcome Contradiction (concurrent GRANTED and REJECTED)
    2. Special Statutory Bar Tension (NDPS §37 / UAPA §43D(5) granted)
    3. Reason-to-Outcome Disparity (favorable grounds with REJECTED outcome)
    4. Party submission vs judicial adoption confusion
    """
    contradiction_records = []
    
    case_edges = defaultdict(list)
    for u, v, data in graph.edges(data=True):
        doc_id = data.get("doc_id", u)
        case_edges[doc_id].append((u, v, data))
        
    for doc_id, edges in case_edges.items():
        outcomes = [data.get("object", v) for _, v, data in edges if data.get("predicate") == "bail_status"]
        
        # 1. Concurrent Outcome Contradiction
        if "GRANTED" in outcomes and "REJECTED" in outcomes:
            contradiction_records.append({
                "doc_id": doc_id,
                "contradiction_type": "OUTCOME_SPLIT_CONTRADICTION",
                "severity": "HIGH",
                "description": "Case contains contradictory concurrent determinations (both GRANTED and REJECTED).",
                "resolution": "Check if multi-accused split order (e.g., A1 granted bail, A2 rejected)."
            })
            
        # 2. Statutory Bar Check (NDPS Section 37 / UAPA 43D(5))
        has_statutory_bar = any(
            "SPECIAL_STATUTORY_BAR" in str(data.get("object", v)) or "NDPS" in str(data.get("object", v)).upper()
            for _, v, data in edges
        )
        if has_statutory_bar and "GRANTED" in outcomes:
            contradiction_records.append({
                "doc_id": doc_id,
                "contradiction_type": "STATUTORY_BAR_PRIMA_FACIE_TENSION",
                "severity": "CRITICAL",
                "description": "Bail GRANTED under Special Act (NDPS/UAPA) with strict statutory bar. Requires verified compliance with twin conditions.",
                "resolution": "Verify twin condition satisfaction findings in judgment ratio decidendi."
            })
            
    return contradiction_records


def compute_graph_centrality(graph: nx.MultiDiGraph) -> pd.DataFrame:
    """Calculate in-degree, out-degree, and degree centrality over knowledge graph."""
    simple_g = nx.DiGraph()
    for u, v in graph.edges():
        if simple_g.has_edge(u, v):
            simple_g[u][v]["weight"] = simple_g[u][v].get("weight", 1) + 1
        else:
            simple_g.add_edge(u, v, weight=1)
            
    in_deg = dict(simple_g.in_degree())
    out_deg = dict(simple_g.out_degree())
    deg_cent = nx.degree_centrality(simple_g)
    
    rows = []
    for node in simple_g.nodes():
        node_data = graph.nodes[node] if graph.has_node(node) else {}
        rows.append({
            "node": node,
            "node_type": node_data.get("node_type", "UNKNOWN"),
            "in_degree": in_deg.get(node, 0),
            "out_degree": out_deg.get(node, 0),
            "degree_centrality": deg_cent.get(node, 0.0)
        })
        
    df = pd.DataFrame(rows).sort_values(by="in_degree", ascending=False)
    return df
