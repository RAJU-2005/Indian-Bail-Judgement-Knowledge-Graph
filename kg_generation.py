"""
Knowledge Graph Generation & Serialization (Stages 5 & 6)
Assembles heterogeneous MultiDiGraph from entities, triples, and reasons,
and serializes graph to JSON node-link format and CSV tables.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import networkx as nx
import pandas as pd


def build_knowledge_graph(
    triples_df: pd.DataFrame,
    entities_df: Optional[pd.DataFrame] = None,
    reasons_df: Optional[pd.DataFrame] = None,
    inferred_edges: Optional[List[Dict[str, Any]]] = None
) -> nx.MultiDiGraph:
    """
    Construct a heterogeneous NetworkX MultiDiGraph from extracted pipeline components.
    """
    G = nx.MultiDiGraph(name="Indian_Legal_Bail_KG")

    # 1. Add Document / Case Nodes
    if not triples_df.empty and "doc_id" in triples_df.columns:
        for doc in triples_df["doc_id"].dropna().unique():
            G.add_node(str(doc), node_type="CASE", label=str(doc))

    # 2. Add Entity Nodes
    if entities_df is not None and not entities_df.empty:
        for _, row in entities_df.iterrows():
            cid = str(row.get("canonical_id", row.get("text", "")))
            cform = str(row.get("canonical_form", row.get("text", "")))
            label = str(row.get("label", "ENTITY"))
            if not G.has_node(cid):
                G.add_node(cid, node_type=label, label=cform)

    # 3. Add Extracted Relationship Triples
    if not triples_df.empty:
        for _, row in triples_df.iterrows():
            sub = str(row["subject"])
            obj = str(row["object"])
            pred = str(row["predicate"])
            
            # Ensure target node exists
            if not G.has_node(obj):
                obj_type = "OUTCOME" if pred == "bail_status" else "LEGAL_CONCEPT"
                G.add_node(obj, node_type=obj_type, label=obj)
                
            G.add_edge(
                sub,
                obj,
                key=row.get("triple_id", f"edge_{pred}"),
                predicate=pred,
                confidence=float(row.get("confidence", 0.9)),
                doc_id=row.get("doc_id", ""),
                sentence_id=row.get("sentence_id", ""),
                evidence=str(row.get("evidence_sentence", ""))[:200]
            )

    # 4. Add Grounded Reason Nodes and Edges
    if reasons_df is not None and not reasons_df.empty:
        for _, r in reasons_df.iterrows():
            rid = str(r.get("reason_id", f"RSN_{_}"))
            doc_id = str(r.get("doc_id", ""))
            cat = str(r.get("reason_category", "UNKNOWN"))
            stance = str(r.get("court_stance", "NEUTRAL"))
            attr = str(r.get("attribution", "COURT_OBSERVATION"))
            
            G.add_node(
                rid,
                node_type="REASON",
                label=cat,
                reason_category=cat,
                court_stance=stance,
                attribution=attr,
                page_number=r.get("page_number", 1)
            )
            
            if G.has_node(doc_id):
                G.add_edge(
                    doc_id,
                    rid,
                    predicate="has_reason",
                    confidence=0.91,
                    doc_id=doc_id,
                    sentence_id=r.get("sentence_id", "")
                )

    # 5. Add Inferred Edges
    if inferred_edges:
        for inf in inferred_edges:
            sub = str(inf["subject"])
            obj = str(inf["object"])
            pred = str(inf["predicate"])
            if not G.has_node(obj):
                G.add_node(obj, node_type="INFERRED_PROPERTY", label=obj)
            G.add_edge(
                sub,
                obj,
                predicate=pred,
                inferred=True,
                confidence=float(inf.get("confidence", 0.9)),
                doc_id=inf.get("doc_id", "")
            )

    return G


def export_knowledge_graph(
    graph: nx.MultiDiGraph,
    output_dir: str
) -> Tuple[Path, Path, Path]:
    """
    Serializes graph to JSON node-link format, nodes CSV, and edges CSV.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    # 1. JSON Node-Link export
    json_path = out_path / "reasoned_knowledge_graph.json"
    graph_data = nx.node_link_data(graph)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(graph_data, f, indent=2)

    # 2. Nodes CSV export
    nodes_csv = out_path / "kg_nodes.csv"
    nodes_list = [
        {"node_id": n, "node_type": d.get("node_type", "UNKNOWN"), "label": d.get("label", str(n))}
        for n, d in graph.nodes(data=True)
    ]
    pd.DataFrame(nodes_list).to_csv(nodes_csv, index=False)

    # 3. Edges CSV export
    edges_csv = out_path / "kg_edges.csv"
    edges_list = [
        {
            "subject": u,
            "object": v,
            "predicate": d.get("predicate", "related_to"),
            "confidence": d.get("confidence", 1.0),
            "doc_id": d.get("doc_id", ""),
            "inferred": d.get("inferred", False)
        }
        for u, v, d in graph.edges(data=True)
    ]
    pd.DataFrame(edges_list).to_csv(edges_csv, index=False)

    return json_path, nodes_csv, edges_csv


def get_document_subgraph(graph: nx.MultiDiGraph, doc_id: str) -> nx.MultiDiGraph:
    """Extract a 1-hop neighborhood subgraph for a given document/case ID."""
    subgraph = nx.MultiDiGraph()
    if not graph.has_node(doc_id):
        return subgraph
        
    subgraph.add_node(doc_id, **graph.nodes[doc_id])
    for u, v, k, d in graph.edges(keys=True, data=True):
        if u == doc_id or v == doc_id or d.get("doc_id") == doc_id:
            if not subgraph.has_node(u):
                subgraph.add_node(u, **graph.nodes[u])
            if not subgraph.has_node(v):
                subgraph.add_node(v, **graph.nodes[v])
            subgraph.add_edge(u, v, key=k, **d)
            
    return subgraph
