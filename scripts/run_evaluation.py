#!/usr/bin/env python3
"""
run_evaluation.py
=================
Full Top-k accuracy evaluation of ChemRAG on the test set.
Also runs the popularity baseline and ablation study.

Usage
-----
python scripts/run_evaluation.py \
    --index_dir  results/ \
    --n_eval     500 \
    --ablation
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline  import ChemRAGPipeline
from src.evaluate  import Evaluator
from src.fingerprints import FingerprintEncoder
from src.faiss_index  import FAISSIndex

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt = "%H:%M:%S",
)
logger = logging.getLogger("evaluate")


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate ChemRAG")
    p.add_argument("--index_dir", default="results/",
                   help="Directory with saved FAISS index and CSVs")
    p.add_argument("--config",    default="configs/config.yaml")
    p.add_argument("--n_eval",    type=int, default=500,
                   help="Number of test reactions to evaluate")
    p.add_argument("--seed",      type=int, default=42)
    p.add_argument("--ablation",  action="store_true",
                   help="Run fingerprint and neighbourhood ablation")
    p.add_argument("--save_csv",  action="store_true",
                   help="Save results to results/evaluation.csv")
    return p.parse_args()


def load_data(index_dir: str):
    od   = Path(index_dir)
    test = pd.read_csv(od / "test.csv")
    train = pd.read_csv(od / "train.csv")
    return train, test


def main():
    args = parse_args()
    od   = Path(args.index_dir)

    logger.info("Loading data …")
    try:
        df_train, df_test = load_data(args.index_dir)
    except FileNotFoundError:
        logger.error(
            "Could not find train.csv / test.csv in %s. "
            "Run build_index.py first.", args.index_dir
        )
        sys.exit(1)

    logger.info("Loading pipeline …")
    pipeline = ChemRAGPipeline.from_config(args.config)
    pipeline.load(args.index_dir)
    evaluator = Evaluator(pipeline, top_k_values=[1, 3, 5])

    # ── Popularity baseline ───────────────────────────────────
    logger.info("Running popularity baseline (Ball et al. 2025) …")
    Evaluator.popularity_baseline(df_train, df_test, n_eval=args.n_eval, seed=args.seed)

    # ── Main evaluation ───────────────────────────────────────
    logger.info("Running ChemRAG evaluation …")
    metrics = evaluator.evaluate(df_test, n_eval=args.n_eval, seed=args.seed)

    if args.save_csv:
        pd.DataFrame([metrics]).to_csv(od / "evaluation.csv", index=False)
        logger.info("Saved → %s", od / "evaluation.csv")

    # ── Ablation ──────────────────────────────────────────────
    if args.ablation:
        logger.info("Running fingerprint ablation …")
        _run_ablation(args, df_train, df_test, evaluator, od)


def _run_ablation(args, df_train, df_test, evaluator, od):
    """Reproduce Table 3 (ablation) from the paper."""
    from src.faiss_index import FAISSIndex
    from src.fingerprints import FingerprintEncoder

    print("\n" + "=" * 65)
    print("ABLATION STUDY — Fingerprint Choice")
    print("=" * 65)

    configs = [
        ("Morgan product (K=5)",  "morgan_product", 5),
        ("Morgan concat  (K=5)",  "morgan_concat",  5),
        ("DRFP           (K=5)",  "drfp",           5),
        ("Morgan product (K=15)", "morgan_product",  15),
        ("DRFP           (K=15)", "drfp",           15),
    ]

    rows = []
    for label, fp_type, k in configs:
        logger.info("Ablation: %s", label)
        enc  = FingerprintEncoder(fp_type=fp_type)
        idx  = FAISSIndex(dim=enc.dim)

        # Re-encode with different fingerprint
        fps = enc.encode_batch(
            df_train["smiles"].tolist(), desc=f"Encoding ({fp_type})"
        )
        idx.build(fps)

        from src.pipeline import ChemRAGPipeline
        p           = ChemRAGPipeline.from_config(args.config)
        p.encoder   = enc
        p.index     = idx
        p._kb       = df_train.reset_index(drop=True)
        p.top_k_return = k

        evaluator.pipeline = p
        m = evaluator.evaluate(df_test, n_eval=args.n_eval, seed=args.seed)
        rows.append({
            "config":       label,
            "solvent_T1":   round(m["solvent_top1"]  * 100, 2),
            "solvent_T3":   round(m["solvent_top3"]  * 100, 2),
            "catalyst_T1":  round(m["catalyst_top1"] * 100, 2),
            "catalyst_T3":  round(m["catalyst_top3"] * 100, 2),
        })

    abl_df = pd.DataFrame(rows)
    print(abl_df.to_string(index=False))
    abl_df.to_csv(od / "ablation.csv", index=False)
    logger.info("Ablation saved → %s", od / "ablation.csv")


if __name__ == "__main__":
    main()
