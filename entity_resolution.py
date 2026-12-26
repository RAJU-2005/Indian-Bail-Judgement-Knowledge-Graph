"""
Entity Normalization, Resolution & Dimensionality Reduction (Stage 4)
Provides surface form canonicalization, alias dictionary mapping, string similarity,
TF-IDF + TruncatedSVD (LSA), and canonical cluster assignment for legal entities.
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.metrics.pairwise import cosine_similarity


def load_alias_dictionary(config_path: Optional[str] = None) -> Dict[str, str]:
    """Load alias dictionary mapping abbreviations/variations to canonical forms."""
    flat_map = {}
    
    # Built-in baseline mappings
    baseline_map = {
        "DHC": "High Court of Delhi",
        "DELHI HIGH COURT": "High Court of Delhi",
        "BOMBAY HIGH COURT": "High Court of Judicature at Bombay",
        "HIGH COURT OF BOMBAY": "High Court of Judicature at Bombay",
        "ALLAHABAD HIGH COURT": "High Court of Judicature at Allahabad",
        "SUPREME COURT": "Supreme Court of India",
        "SC": "Supreme Court of India",
        "APEX COURT": "Supreme Court of India",
        "HON'BLE SUPREME COURT": "Supreme Court of India",
        "STATE": "State of NCT of Delhi",
        "STATE (NCT OF DELHI)": "State of NCT of Delhi",
        "GOVT OF NCT OF DELHI": "State of NCT of Delhi",
        "NCT OF DELHI": "State of NCT of Delhi",
        "CBI": "Central Bureau of Investigation",
        "ED": "Directorate of Enforcement",
        "ENFORCEMENT DIRECTORATE": "Directorate of Enforcement",
        "NIA": "National Investigation Agency",
        "CRPC": "Code of Criminal Procedure, 1973",
        "CR.P.C.": "Code of Criminal Procedure, 1973",
        "CODE OF CRIMINAL PROCEDURE": "Code of Criminal Procedure, 1973",
        "IPC": "Indian Penal Code, 1860",
        "I.P.C.": "Indian Penal Code, 1860",
        "INDIAN PENAL CODE": "Indian Penal Code, 1860",
        "NDPS": "Narcotic Drugs and Psychotropic Substances Act, 1985",
        "NDPS ACT": "Narcotic Drugs and Psychotropic Substances Act, 1985",
        "POCSO": "Protection of Children from Sexual Offences Act, 2012",
        "POCSO ACT": "Protection of Children from Sexual Offences Act, 2012",
        "UAPA": "Unlawful Activities (Prevention) Act, 1967",
        "PMLA": "Prevention of Money Laundering Act, 2002"
    }
    flat_map.update({k.upper(): v for k, v in baseline_map.items()})

    target_cfg = Path(config_path) if config_path else Path("configs/alias_dictionary.json")
    if target_cfg.exists():
        with open(target_cfg, "r", encoding="utf-8") as f:
            raw_cfg = json.load(f)
            # If nested taxonomy {CATEGORY: {CANONICAL: [ALIASES]}}
            if isinstance(raw_cfg, dict):
                for k1, v1 in raw_cfg.items():
                    if isinstance(v1, dict):
                        for canon, aliases in v1.items():
                            flat_map[canon.upper()] = canon
                            if isinstance(aliases, list):
                                for al in aliases:
                                    flat_map[str(al).upper()] = canon
                    elif isinstance(v1, str):
                        flat_map[k1.upper()] = v1

    return flat_map



def canonicalize_surface_form(text: str, entity_type: str = "") -> str:
    """
    Standardize text surface form:
    - Unicode whitespace collapse
    - Upper-case normalization
    - Strip common legal prefixes (e.g. 'State of', 'FIR No.', 'Shri', 'Hon'ble')
    """
    if not isinstance(text, str):
        return ""
    
    clean = re.sub(r"\s+", " ", text).strip().upper()
    
    # Strip honorifics
    clean = re.sub(r"^(?:HON'BLE\s+MR\.?\s+JUSTICE|HON'BLE\s+MS\.?\s+JUSTICE|JUSTICE|MR\.?\s+JUSTICE|HON'BLE)\s+", "", clean, flags=re.I)
    clean = re.sub(r"^(?:SHRI|SMT\.?|MR\.?|MS\.?|DR\.?)\s+", "", clean, flags=re.I)
    
    # Strip common leading case prefixes
    clean = re.sub(r"^(?:THE\s+STATE\s+OF|STATE\s+OF)\s+", "STATE OF ", clean, flags=re.I)
    clean = re.sub(r"^(?:FIR\s+NO\.?|CRIME\s+NO\.?)\s*", "FIR NO. ", clean, flags=re.I)
    
    return clean.strip()


def compute_levenshtein_similarity(str1: str, str2: str) -> float:
    """Compute normalized Levenshtein string similarity in range [0, 1]."""
    s1, s2 = str1.lower(), str2.lower()
    if s1 == s2:
        return 1.0
    len1, len2 = len(s1), len(s2)
    if len1 == 0 or len2 == 0:
        return 0.0
        
    dp = [[0] * (len2 + 1) for _ in range(len1 + 1)]
    for i in range(len1 + 1):
        dp[i][0] = i
    for j in range(len2 + 1):
        dp[0][j] = j
        
    for i in range(1, len1 + 1):
        for j in range(1, len2 + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,      # deletion
                dp[i][j - 1] + 1,      # insertion
                dp[i - 1][j - 1] + cost # substitution
            )
            
    dist = dp[len1][len2]
    max_len = max(len1, len2)
    return 1.0 - (dist / max_len)


class EntityClusterResolver:
    """
    Clusters and resolves legal entity mentions using:
    1. Surface canonicalization & Alias Dictionary lookup
    2. Character N-Gram TF-IDF + TruncatedSVD (LSA) dense representations
    3. Cosine similarity thresholding
    """
    def __init__(self, n_components: int = 50, similarity_threshold: float = 0.82, alias_dict: Optional[Dict[str, str]] = None):
        self.n_components = n_components
        self.similarity_threshold = similarity_threshold
        self.alias_dict = alias_dict or load_alias_dictionary()
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=1000)
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.is_fitted = False

    def fit_transform(self, entity_texts: List[str]) -> np.ndarray:
        """Fit TF-IDF and TruncatedSVD on unique canonical entity strings."""
        if len(entity_texts) == 0:
            return np.zeros((0, self.n_components))
        
        # If fewer entities than components, adjust components
        actual_comp = min(self.n_components, len(entity_texts) - 1, 1000)
        if actual_comp < 1:
            actual_comp = 1
        self.svd = TruncatedSVD(n_components=actual_comp, random_state=42)
        
        X_tfidf = self.vectorizer.fit_transform(entity_texts)
        X_dense = self.svd.fit_transform(X_tfidf)
        self.is_fitted = True
        return X_dense

    def transform(self, entity_texts: List[str]) -> np.ndarray:
        """Transform new entity strings using fitted vectorizer and SVD."""
        if not self.is_fitted:
            raise ValueError("EntityClusterResolver is not fitted yet.")
        X_tfidf = self.vectorizer.transform(entity_texts)
        return self.svd.transform(X_tfidf)

    def resolve_mentions(self, mentions_df: pd.DataFrame) -> pd.DataFrame:
        """
        Takes a DataFrame containing 'text' and 'label', applies canonicalization,
        alias mapping, and assigns canonical_id and canonical_form.
        """
        if mentions_df.empty:
            return mentions_df

        df = mentions_df.copy()
        
        # 1. Surface canonicalization
        df["surface_clean"] = df["text"].apply(canonicalize_surface_form)
        
        # 2. Alias mapping lookup
        df["canonical_form"] = df["surface_clean"].apply(
            lambda x: self.alias_dict.get(x, x)
        )
        
        # 3. Cluster unique forms
        unique_forms = df["canonical_form"].unique().tolist()
        
        if len(unique_forms) > 1 and len(unique_forms) > self.n_components:
            X_dense = self.fit_transform(unique_forms)
            sim_matrix = cosine_similarity(X_dense)
            
            canonical_clusters = {}
            cluster_counter = 1
            assigned = {}
            
            for i, form in enumerate(unique_forms):
                if i in assigned:
                    continue
                c_id = f"ENT_CANON_{cluster_counter:05d}"
                canonical_clusters[c_id] = [form]
                assigned[i] = c_id
                
                # Check neighbors
                for j in range(i + 1, len(unique_forms)):
                    if j not in assigned and sim_matrix[i, j] >= self.similarity_threshold:
                        assigned[j] = c_id
                        canonical_clusters[c_id].append(unique_forms[j])
                        
                cluster_counter += 1
            
            form_to_id = {form: assigned[i] for i, form in enumerate(unique_forms)}
        else:
            # Deterministic unique ID mapping when corpus is small
            form_to_id = {form: f"ENT_CANON_{i+1:05d}" for i, form in enumerate(unique_forms)}
            
        df["canonical_id"] = df["canonical_form"].map(form_to_id)
        return df
