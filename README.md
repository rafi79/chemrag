# ChemRAG: Chemistry-Aware Retrieval-Augmented Pipeline for Reaction Condition Prediction

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Paper](https://img.shields.io/badge/Paper-IEEE-red)](paper/chemrag_ieee_final.pdf)

> **Training-free reaction condition prediction using DRFP + FAISS + Chemistry-Aware Reranking**

ChemRAG achieves **88.3% Top-1 catalyst accuracy** and **39.0% Top-1 solvent accuracy** on 247,317 USPTO-LLM reactions — with **zero model training**.

---

## Architecture

```
Query SMILES (reactants >> products)
        │
        ▼
┌─────────────────────────────────────┐
│  Stage 1: DRFP + FAISS Retrieval    │
│  • 2048-bit DRFP fingerprint        │
│  • FAISS IVF-Flat index (197K rxns) │
│  • Top-50 candidates in < 5ms       │
└────────────────┬────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────┐
│  Stage 2: Chemistry-Aware Reranker  │
│  • Structural features   (192-dim)  │
│  • Reaction-centre       ( 32-dim)  │
│  • Functional groups     ( 40-dim)  │
│  • Pharmacophore         ( 16-dim)  │
│  • Reaction type         ( 20-dim)  │
│  • Polarity + Steric     ( 32-dim)  │
│  Total: 332-dim reranker            │
└────────────────┬────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────┐
│  Stage 3: Weighted Majority Vote    │
│  • Similarity-weighted aggregation  │
│  • Outputs: solvent, catalyst,      │
│    temperature, confidence scores   │
└─────────────────────────────────────┘
```

---

## Project Structure

```
chemrag/
├── README.md
├── LICENSE
├── requirements.txt
├── setup.py
├── configs/
│   └── config.yaml              # All hyperparameters
├── src/
│   ├── __init__.py
│   ├── preprocessing.py         # USPTO-LLM preprocessing pipeline
│   ├── fingerprints.py          # DRFP + Morgan fingerprint encoding
│   ├── faiss_index.py           # FAISS index build & query
│   ├── reranker.py              # 332-dim chemistry-aware reranker
│   ├── pipeline.py              # Full ChemRAG pipeline
│   └── evaluate.py              # Top-k accuracy evaluation
├── scripts/
│   ├── build_index.py           # Build FAISS index from scratch
│   ├── run_prediction.py        # Predict conditions for a SMILES
│   └── run_evaluation.py        # Full evaluation on test set
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_build_pipeline.ipynb
│   ├── 03_evaluation.ipynb
│   └── 04_ablation_study.ipynb
├── data/
│   └── README.md                # Data download instructions
└── results/
    └── README.md                # Results summary
```

---

## Quick Start

### 1. Install dependencies

```bash
git clone https://github.com/your-username/chemrag.git
cd chemrag
pip install -r requirements.txt
```

### 2. Download USPTO-LLM dataset

```bash
# Download from Zenodo (doi: 10.5281/zenodo.14396156)
wget https://zenodo.org/records/14396156/files/uspto_llm_clean.csv
mv uspto_llm_clean.csv data/
```

### 3. Build the FAISS index

```bash
python scripts/build_index.py \
    --data_path data/uspto_llm_clean.csv \
    --output_dir results/ \
    --fp_type drfp
```

### 4. Predict conditions for a reaction

```bash
python scripts/run_prediction.py \
    --smiles "CCO.CC(=O)Cl>>CC(=O)OCC" \
    --index_dir results/
```

### 5. Run full evaluation

```bash
python scripts/run_evaluation.py \
    --data_path data/uspto_llm_clean.csv \
    --index_dir results/ \
    --n_eval 500
```

---

## Results

| Method | Solvent T-1 | Solvent T-3 | Catalyst T-1 | Catalyst T-3 |
|--------|------------|------------|--------------|--------------|
| Popularity baseline | 12.4% | 21.3% | 61.2% | 61.2% |
| Morgan RAG (K=5) | 32.0% | 48.5% | 88.0% | 94.0% |
| Morgan RAG (K=15) | 35.5% | 53.0% | 88.1% | 94.1% |
| DRFP RAG (no reranker) | 37.6% | 51.0% | 87.8% | 92.2% |
| **ChemRAG (ours)** | **39.0%** | **53.3%** | **88.3%** | **93.0%** |

---

## Citation

```bibtex
@inproceedings{chemrag2025,
  title     = {ChemRAG: A Chemistry-Aware Retrieval-Augmented Pipeline
               for Reaction Condition Prediction},
  author    = {Anonymous},
  booktitle = {IEEE Conference},
  year      = {2025}
}
```

---

## License

MIT License — see [LICENSE](LICENSE).
