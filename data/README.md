# Data

## USPTO-LLM Dataset

Download from Zenodo:

```bash
wget https://zenodo.org/records/14396156/files/uspto_llm_clean.csv -O data/uspto_llm_clean.csv
```

**Citation:**
```
Hossain, A. (2024). Preprocessed Chemistry Dataset (USPTO-LLM).
Zenodo. doi:10.5281/zenodo.14396156
```

**Columns:**
| Column | Description |
|--------|-------------|
| `id` | Reaction ID from patent |
| `class` | Reaction class (-1 = unlabelled) |
| `smiles` | Reaction SMILES (`reactants>>products`) |
| `n_reactants` | Number of reactant molecules |
| `solvents` | Semicolon-delimited primary solvents |
| `catalysts` | Semicolon-delimited catalysts/reagents |
| `temperature` | Free-text temperature (e.g. "room temperature", "0", "80") |
| `time_sec` | Duration in seconds or text ("overnight") |
| `smiles_len` | Length of SMILES string |
| `valid` | Boolean validity flag |
