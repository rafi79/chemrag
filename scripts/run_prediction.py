#!/usr/bin/env python3
"""
run_prediction.py
=================
Predict reaction conditions for a single SMILES string.

Usage
-----
python scripts/run_prediction.py \
    --smiles "CCO.CC(=O)Cl>>CC(=O)OCC" \
    --index_dir results/

Or interactively:
    python scripts/run_prediction.py --interactive --index_dir results/
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline import ChemRAGPipeline

logging.basicConfig(level=logging.WARNING)


def parse_args():
    p = argparse.ArgumentParser(
        description="Predict reaction conditions with ChemRAG"
    )
    p.add_argument("--smiles",      default=None,
                   help="Reaction SMILES (reactants>>products)")
    p.add_argument("--index_dir",   default="results/",
                   help="Directory with saved FAISS index")
    p.add_argument("--config",      default="configs/config.yaml")
    p.add_argument("--interactive", action="store_true",
                   help="Run interactive prediction loop")
    p.add_argument("--json",        action="store_true",
                   help="Output raw JSON instead of formatted text")
    p.add_argument("--top_k",       type=int, default=3,
                   help="Number of top conditions to show")
    return p.parse_args()


def display_result(smiles: str, result: dict, top_k: int = 3) -> None:
    print()
    print("═" * 60)
    print(f"Query: {smiles[:70]}{'…' if len(smiles) > 70 else ''}")
    print("─" * 60)
    print("  SOLVENTS:")
    for i, s in enumerate(result["rag_solvents"][:top_k], 1):
        bar = "█" * int(s["confidence"] * 20)
        print(f"    {i}. {s['confidence']*100:5.1f}%  {bar:<20}  {s['name'][:40]}")
    print()
    print("  CATALYSTS:")
    for i, c in enumerate(result["rag_catalysts"][:top_k], 1):
        bar = "█" * int(c["confidence"] * 20)
        print(f"    {i}. {c['confidence']*100:5.1f}%  {bar:<20}  {c['name'][:40]}")
    t = result["rag_temp"]
    print()
    print(f"  TEMPERATURE  : {t}°C" if t is not None else "  TEMPERATURE  : not predicted")
    print()
    print(f"  TOP-{len(result['neighbours'])} RETRIEVED REACTIONS:")
    for n in result["neighbours"][:3]:
        print(f"    score={n['combined_score']:.3f}  "
              f"solvent={n['solvent'][:30]:<30}  "
              f"catalyst={n['catalyst'][:25]}")
    print("═" * 60)


def load_pipeline(index_dir: str, config: str) -> ChemRAGPipeline:
    pipeline = ChemRAGPipeline.from_config(config)
    pipeline.load(index_dir)
    return pipeline


def main():
    args = parse_args()

    print("Loading ChemRAG pipeline …")
    try:
        pipeline = load_pipeline(args.index_dir, args.config)
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        print("Run scripts/build_index.py first to create the index.")
        sys.exit(1)

    if args.interactive:
        print("\nChemRAG Interactive Mode")
        print("Enter a reaction SMILES (reactants>>products) or 'quit' to exit.\n")
        while True:
            try:
                smiles = input("SMILES > ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if smiles.lower() in ("quit", "exit", "q"):
                break
            if not smiles or ">>" not in smiles:
                print("  Invalid SMILES — must contain '>>'")
                continue
            result = pipeline.predict(smiles)
            if args.json:
                print(json.dumps(result, indent=2))
            else:
                display_result(smiles, result, args.top_k)

    elif args.smiles:
        result = pipeline.predict(args.smiles)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            display_result(args.smiles, result, args.top_k)
    else:
        # Demo with a few test reactions
        demos = [
            "CC1(C(C1)[Si](C)(C)C)O.CS(=O)(=O)Cl>>CC1(C(C1)[SiH2]CC(C)(C)C)OS(=O)(=O)C",
            "CCO.CC(=O)Cl>>CC(=O)OCC",
            "c1ccccc1Br.OB(O)c1ccccc1>>c1ccc(-c2ccccc2)cc1",
        ]
        for smi in demos:
            result = pipeline.predict(smi)
            display_result(smi, result, args.top_k)


if __name__ == "__main__":
    main()
