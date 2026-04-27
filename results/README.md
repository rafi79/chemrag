# Results

After running `scripts/build_index.py` and `scripts/run_evaluation.py`,
this directory will contain:

| File | Description |
|------|-------------|
| `faiss.index` | FAISS IVF-Flat index (197K reaction fingerprints) |
| `index_reactions.csv` | Knowledge-base DataFrame |
| `train.csv` | Training split |
| `val.csv` | Validation split |
| `test.csv` | Test split |
| `evaluation.csv` | Top-k accuracy results |
| `ablation.csv` | Ablation study results |

## Expected Results (500-reaction evaluation)

| Method | Solvent T-1 | Solvent T-3 | Catalyst T-1 | Catalyst T-3 |
|--------|------------|------------|--------------|--------------|
| Popularity | 12.4% | 21.3% | 61.2% | 61.2% |
| Morgan RAG (K=5) | 32.0% | 48.5% | 88.0% | 94.0% |
| DRFP RAG | 37.6% | 51.0% | 87.8% | 92.2% |
| **ChemRAG** | **39.0%** | **53.3%** | **88.3%** | **93.0%** |
