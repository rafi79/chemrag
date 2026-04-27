"""
evaluate.py
===========
Top-k accuracy evaluation for ChemRAG.

Metrics (Gao et al. 2018, Reacon 2025):
  - Top-1 / Top-3 / Top-5 accuracy for solvent and catalyst
  - Normalised string matching (lower-case, alphanumeric only)
"""

import logging
import re
from typing import Dict, List

import numpy as np
import pandas as pd
from tqdm import tqdm

from .pipeline import ChemRAGPipeline

logger = logging.getLogger(__name__)


def _norm(s: str) -> str:
    """Normalise condition string for comparison."""
    return re.sub(r"[^a-z0-9]", "", str(s).lower().strip())


class Evaluator:
    """
    Evaluates a ChemRAGPipeline on a test DataFrame.

    Parameters
    ----------
    pipeline : ChemRAGPipeline
        A built/loaded pipeline.
    top_k_values : list of int
        Accuracy thresholds to report (default [1, 3, 5]).
    """

    def __init__(
        self,
        pipeline:     ChemRAGPipeline,
        top_k_values: List[int] = None,
    ):
        self.pipeline    = pipeline
        self.top_k_values = top_k_values or [1, 3, 5]

    # ── Main evaluation ───────────────────────────────────────

    def evaluate(
        self,
        df_test:  pd.DataFrame,
        n_eval:   int = 500,
        seed:     int = 42,
    ) -> Dict[str, float]:
        """
        Run evaluation on a random sample of df_test.

        Returns
        -------
        dict mapping metric names (e.g. 'solvent_top1') to accuracy floats.
        """
        sample = (
            df_test.sample(min(n_eval, len(df_test)), random_state=seed)
            .reset_index(drop=True)
        )
        logger.info("Evaluating on %d reactions …", len(sample))

        log = {
            f"solvent_top{k}":  [] for k in self.top_k_values
        } | {
            f"catalyst_top{k}": [] for k in self.top_k_values
        }

        for _, row in tqdm(sample.iterrows(), total=len(sample),
                           desc="Evaluating"):
            gs = _norm(row.get("solvent",  ""))
            gc = _norm(row.get("catalyst", ""))

            try:
                result = self.pipeline.predict(row["smiles"])
            except Exception as e:
                logger.debug("Prediction failed: %s", e)
                for k in self.top_k_values:
                    log[f"solvent_top{k}"].append(0)
                    log[f"catalyst_top{k}"].append(0)
                continue

            solvents  = [_norm(s["name"]) for s in result["rag_solvents"]]
            catalysts = [_norm(c["name"]) for c in result["rag_catalysts"]]

            for k in self.top_k_values:
                log[f"solvent_top{k}"].append(int(gs in solvents[:k]))
                log[f"catalyst_top{k}"].append(int(gc in catalysts[:k]))

        metrics = {key: float(np.mean(vals)) for key, vals in log.items()}
        self._print_results(metrics, len(sample))
        return metrics

    # ── Popularity baseline ───────────────────────────────────

    @staticmethod
    def popularity_baseline(
        df_train: pd.DataFrame,
        df_test:  pd.DataFrame,
        n_eval:   int = 500,
        seed:     int = 42,
    ) -> Dict[str, float]:
        """
        Evaluate the popularity baseline:
        always predict the most frequent training condition.
        (Ball et al. 2025)
        """
        top_solvent  = df_train["solvent"].value_counts().index[0]
        top_catalyst = df_train["catalyst"].value_counts().index[0]

        sample = df_test.sample(min(n_eval, len(df_test)), random_state=seed)
        s_hit  = (sample["solvent"].apply(_norm)  == _norm(top_solvent)).mean()
        c_hit  = (sample["catalyst"].apply(_norm) == _norm(top_catalyst)).mean()

        logger.info(
            "Popularity baseline  Solvent T-1: %.2f%%  Catalyst T-1: %.2f%%",
            s_hit * 100, c_hit * 100,
        )
        return {
            "solvent_top1":  s_hit,
            "catalyst_top1": c_hit,
            "top_solvent":   top_solvent,
            "top_catalyst":  top_catalyst,
        }

    # ── Ablation helper ───────────────────────────────────────

    def run_ablation(
        self,
        df_test:   pd.DataFrame,
        configs:   List[dict],
        n_eval:    int = 500,
        seed:      int = 42,
    ) -> pd.DataFrame:
        """
        Run multiple evaluation configurations for ablation study.

        Parameters
        ----------
        configs : list of dicts, each with:
            'label' : str   (row label in results table)
            'pipeline' : ChemRAGPipeline  (already built)

        Returns
        -------
        pd.DataFrame with one row per config.
        """
        rows = []
        for cfg in configs:
            label    = cfg["label"]
            pipeline = cfg["pipeline"]
            logger.info("Ablation: %s", label)
            self.pipeline = pipeline
            metrics = self.evaluate(df_test, n_eval=n_eval, seed=seed)
            row     = {"config": label} | {
                k: round(v * 100, 2) for k, v in metrics.items()
            }
            rows.append(row)

        return pd.DataFrame(rows)

    # ── Display ───────────────────────────────────────────────

    @staticmethod
    def _print_results(metrics: Dict[str, float], n: int) -> None:
        w = 50
        print("\n" + "=" * w)
        print("EVALUATION RESULTS")
        print("=" * w)
        print(f"  Reactions evaluated : {n}")
        print()
        for k in [1, 3, 5]:
            sv_key = f"solvent_top{k}"
            ca_key = f"catalyst_top{k}"
            if sv_key in metrics:
                print(f"  Solvent  Top-{k}       : {metrics[sv_key]*100:.2f}%")
        print()
        for k in [1, 3, 5]:
            sv_key = f"solvent_top{k}"
            ca_key = f"catalyst_top{k}"
            if ca_key in metrics:
                print(f"  Catalyst Top-{k}       : {metrics[ca_key]*100:.2f}%")
        print("=" * w + "\n")
