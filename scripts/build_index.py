#!/usr/bin/env python3
"""
build_index.py
==============
Build the ChemRAG FAISS index from the USPTO-LLM dataset.

Usage
-----
python scripts/build_index.py \
    --data_path  data/uspto_llm_clean.csv \
    --output_dir results/ \
    --config     configs/config.yaml \
    --fp_type    drfp

Saves to output_dir:
  faiss.index            FAISS IVF-Flat index
  index_reactions.csv    Knowledge-base DataFrame
"""

import argparse
import logging
import sys
from pathlib import Path

# Make src importable from scripts/
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing import USPTOPreprocessor
from src.pipeline      import ChemRAGPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("build_index")


def parse_args():
    p = argparse.ArgumentParser(description="Build ChemRAG FAISS index")
    p.add_argument("--data_path",   required=True,
                   help="Path to uspto_llm_clean.csv")
    p.add_argument("--output_dir",  default="results/",
                   help="Directory to save index and knowledge base")
    p.add_argument("--config",      default="configs/config.yaml",
                   help="YAML config file")
    p.add_argument("--fp_type",     default="drfp",
                   choices=["drfp", "morgan_product", "morgan_concat"],
                   help="Fingerprint type for retrieval")
    p.add_argument("--batch_size",  type=int, default=1000,
                   help="Fingerprint encoding batch size")
    p.add_argument("--train_frac",  type=float, default=0.80)
    p.add_argument("--val_frac",    type=float, default=0.10)
    p.add_argument("--seed",        type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()

    # ── Preprocess ────────────────────────────────────────────
    logger.info("Step 1/3  Preprocessing USPTO-LLM …")
    prep = USPTOPreprocessor(seed=args.seed)
    df_train, df_val, df_test = prep.fit_transform(
        csv_path   = args.data_path,
        train_frac = args.train_frac,
        val_frac   = args.val_frac,
    )

    stats = prep.get_stats(df_train)
    logger.info("Train split stats:")
    for k, v in stats.items():
        logger.info("  %-22s : %s", k, f"{v:.4f}" if isinstance(v, float) else v)

    # Save splits
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df_train.to_csv(out / "train.csv", index=False)
    df_val.to_csv(out   / "val.csv",   index=False)
    df_test.to_csv(out  / "test.csv",  index=False)
    logger.info("Splits saved → %s", out)

    # ── Build pipeline ────────────────────────────────────────
    logger.info("Step 2/3  Building ChemRAG pipeline (fp=%s) …", args.fp_type)
    pipeline = ChemRAGPipeline.from_config(args.config)
    # Override fp_type from CLI
    from src.fingerprints import FingerprintEncoder
    pipeline.encoder = FingerprintEncoder(fp_type=args.fp_type)
    from src.faiss_index  import FAISSIndex
    pipeline.index   = FAISSIndex(dim=pipeline.encoder.dim)

    pipeline.build(
        df_train   = df_train,
        output_dir = str(out),
        batch_size = args.batch_size,
    )

    # ── Verify ───────────────────────────────────────────────
    logger.info("Step 3/3  Verification …")
    test_smi = df_test.iloc[0]["smiles"]
    result   = pipeline.predict(test_smi)
    logger.info("Test query: %s …", test_smi[:60])
    logger.info("Top solvent:  %s", result["rag_solvents"][0] if result["rag_solvents"]  else "—")
    logger.info("Top catalyst: %s", result["rag_catalysts"][0] if result["rag_catalysts"] else "—")
    logger.info("Temperature:  %s °C", result["rag_temp"])

    logger.info("Done. Index saved to %s", out)


if __name__ == "__main__":
    main()
