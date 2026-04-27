"""
pipeline.py
===========
Full ChemRAG three-stage pipeline.

  Stage 1: DRFP + FAISS retrieval
  Stage 2: Chemistry-aware reranking (332-dim)
  Stage 3: Similarity-weighted majority-vote aggregation

Usage
-----
  pipeline = ChemRAGPipeline.from_config("configs/config.yaml")
  pipeline.build(df_train)
  result = pipeline.predict("CCO.CC(=O)Cl>>CC(=O)OCC")
"""

import logging
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from .fingerprints import FingerprintEncoder
from .faiss_index   import FAISSIndex
from .reranker       import ChemistryReranker

logger = logging.getLogger(__name__)


class ChemRAGPipeline:
    """
    End-to-end ChemRAG pipeline.

    Parameters
    ----------
    fp_type         : fingerprint type for Stage 1 retrieval
                      ('drfp', 'morgan_product', 'morgan_concat')
    top_k_faiss     : candidates retrieved by FAISS
    top_k_rerank    : candidates after reranking
    top_k_return    : neighbours used in majority vote (K)
    reranker_weights: dict of scoring weights for Eq. 3
    use_gpu         : use GPU for FAISS
    """

    def __init__(
        self,
        fp_type:          str   = "drfp",
        drfp_dim:         int   = 2048,
        drfp_radius:      int   = 3,
        morgan_bits:      int   = 1024,
        morgan_radius:    int   = 2,
        n_list:           int   = 512,
        n_probe:          int   = 32,
        top_k_faiss:      int   = 50,
        top_k_rerank:     int   = 10,
        top_k_return:     int   = 5,
        reranker_weights: Optional[Dict[str, float]] = None,
        use_gpu:          bool  = False,
        gpu_id:           int   = 0,
    ):
        self.top_k_faiss  = top_k_faiss
        self.top_k_rerank = top_k_rerank
        self.top_k_return = top_k_return

        # Components
        self.encoder = FingerprintEncoder(
            fp_type=fp_type,
            drfp_dim=drfp_dim,
            drfp_radius=drfp_radius,
            morgan_bits=morgan_bits,
            morgan_radius=morgan_radius,
        )
        self.index = FAISSIndex(
            dim=self.encoder.dim,
            n_list=n_list,
            n_probe=n_probe,
            use_gpu=use_gpu,
            gpu_id=gpu_id,
        )
        self.reranker = ChemistryReranker(weights=reranker_weights)

        # Knowledge base stored as DataFrame
        self._kb: Optional[pd.DataFrame] = None

    # ── Constructors ──────────────────────────────────────────

    @classmethod
    def from_config(cls, config_path: str) -> "ChemRAGPipeline":
        """Instantiate from a YAML config file."""
        with open(config_path) as f:
            cfg = yaml.safe_load(f)

        fp_cfg  = cfg.get("fingerprints", {})
        fi_cfg  = cfg.get("faiss", {})
        re_cfg  = cfg.get("retrieval", {})
        rk_cfg  = cfg.get("reranker", {})

        return cls(
            fp_type         = fp_cfg.get("fp_type", "drfp"),
            drfp_dim        = fp_cfg.get("drfp_dim", 2048),
            drfp_radius     = fp_cfg.get("drfp_radius", 3),
            morgan_bits     = fp_cfg.get("morgan_bits", 1024),
            morgan_radius   = fp_cfg.get("morgan_radius", 2),
            n_list          = fi_cfg.get("n_list", 512),
            n_probe         = fi_cfg.get("n_probe", 32),
            top_k_faiss     = re_cfg.get("top_k_faiss", 50),
            top_k_rerank    = re_cfg.get("top_k_rerank", 10),
            top_k_return    = re_cfg.get("top_k_return", 5),
            reranker_weights= rk_cfg.get("weights", None),
            use_gpu         = fi_cfg.get("use_gpu", False),
            gpu_id          = fi_cfg.get("gpu_id", 0),
        )

    # ── Build ─────────────────────────────────────────────────

    def build(
        self,
        df_train:   pd.DataFrame,
        output_dir: Optional[str] = None,
        batch_size: int = 1000,
    ) -> None:
        """
        Build the FAISS index and pre-compute chemistry features
        from the training knowledge base.

        Parameters
        ----------
        df_train   : DataFrame with a 'smiles' column
        output_dir : directory to save index + features
        batch_size : DRFP batch size
        """
        self._kb = df_train.reset_index(drop=True)
        smiles   = df_train["smiles"].tolist()

        logger.info("Encoding %d reactions as %s …", len(smiles), self.encoder.fp_type)
        fps = self.encoder.encode_batch(smiles, batch_size=batch_size)

        logger.info("Building FAISS index …")
        self.index.build(fps)

        if output_dir:
            self.save(output_dir)

    # ── Predict ───────────────────────────────────────────────

    def predict(self, query_smiles: str) -> Dict:
        """
        Predict reaction conditions for a query SMILES.

        Returns
        -------
        dict with keys:
          rag_solvents  : list of {name, confidence}
          rag_catalysts : list of {name, confidence}
          rag_temp      : float (°C) or None
          neighbours    : list of top-K retrieved reactions
        """
        if self._kb is None:
            raise RuntimeError("Pipeline not built. Call build() or load() first.")

        # ── Stage 1: FAISS retrieval ──────────────────────────
        qfp   = self.encoder.encode_single(query_smiles)
        dists, idxs = self.index.search(qfp, top_k=self.top_k_faiss)
        dists = dists[0]
        idxs  = idxs[0]

        # Fetch candidate rows
        candidates = []
        valid_dists = []
        for dist, idx in zip(dists, idxs):
            if idx < 0 or idx >= len(self._kb):
                continue
            row = self._kb.iloc[idx]
            candidates.append({
                "smiles":    row["smiles"],
                "solvent":   row.get("solvent",  "not specified"),
                "catalyst":  row.get("catalyst", "not specified"),
                "temp_str":  row.get("temp_str", ""),
                "temp_num":  row.get("temp_num", None),
            })
            valid_dists.append(dist)

        if not candidates:
            return self._empty_result()

        # ── Stage 2: Chemistry-aware reranking ────────────────
        ranked = self.reranker.rerank(
            query_smiles    = query_smiles,
            candidates      = candidates,
            faiss_distances = np.array(valid_dists, dtype=np.float32),
            top_k           = self.top_k_rerank,
        )
        top_k_neighbours = ranked[: self.top_k_return]

        # ── Stage 3: Weighted majority vote ───────────────────
        return self._aggregate(top_k_neighbours)

    def predict_batch(
        self,
        smiles_list: List[str],
        desc:        str = "Predicting",
    ) -> List[Dict]:
        """Predict conditions for a list of SMILES."""
        return [
            self.predict(smi)
            for smi in tqdm(smiles_list, desc=desc)
        ]

    # ── Stage 3: Aggregation ──────────────────────────────────

    @staticmethod
    def _aggregate(neighbours: List[dict]) -> dict:
        """
        Similarity-weighted majority vote for conditions
        (Gao et al. 2018, Eq. 4 in the paper).
        """
        sv: Dict[str, float] = {}
        cv: Dict[str, float] = {}
        temps: List[Tuple[float, float]] = []

        for r in neighbours:
            w  = r["combined_score"]
            s  = r["solvent"]
            c  = r["catalyst"]
            sv[s] = sv.get(s, 0.0) + w
            cv[c] = cv.get(c, 0.0) + w
            t = r.get("temp_num")
            if t is not None:
                try:
                    temps.append((float(t), w))
                except (TypeError, ValueError):
                    pass

        total = sum(r["combined_score"] for r in neighbours) or 1.0

        solvents  = sorted(sv.items(), key=lambda x: -x[1])
        catalysts = sorted(cv.items(), key=lambda x: -x[1])

        avg_temp = None
        if temps:
            tw = sum(t * w for t, w in temps)
            ww = sum(w for _, w in temps)
            avg_temp = round(tw / ww, 1) if ww > 0 else None

        return {
            "rag_solvents": [
                {"name": s, "confidence": round(v / total, 3)}
                for s, v in solvents[:5]
            ],
            "rag_catalysts": [
                {"name": c, "confidence": round(v / total, 3)}
                for c, v in catalysts[:5]
            ],
            "rag_temp":   avg_temp,
            "neighbours": neighbours,
        }

    @staticmethod
    def _empty_result() -> dict:
        return {
            "rag_solvents":  [],
            "rag_catalysts": [],
            "rag_temp":      None,
            "neighbours":    [],
        }

    # ── Save / Load ───────────────────────────────────────────

    def save(self, output_dir: str) -> None:
        """Save index, features, and knowledge-base CSV."""
        od = Path(output_dir)
        od.mkdir(parents=True, exist_ok=True)

        self.index.save(od / "faiss.index")
        if self._kb is not None:
            self._kb.to_csv(od / "index_reactions.csv", index=False)

        logger.info("Pipeline saved → %s", od)

    def load(self, output_dir: str) -> None:
        """Load index and knowledge-base CSV from disk."""
        od = Path(output_dir)

        self.index.load(od / "faiss.index")
        kb_path = od / "index_reactions.csv"
        if kb_path.exists():
            self._kb = pd.read_csv(kb_path)
            logger.info("Knowledge base loaded: %d reactions", len(self._kb))
        else:
            logger.warning("index_reactions.csv not found; knowledge base empty.")

    def __repr__(self) -> str:
        return (
            f"ChemRAGPipeline("
            f"encoder={self.encoder}, "
            f"index={self.index}, "
            f"kb={len(self._kb) if self._kb is not None else 0} rxns)"
        )
