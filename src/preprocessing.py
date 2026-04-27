"""
preprocessing.py
================
Five-step preprocessing pipeline for the USPTO-LLM dataset.

Steps:
  1. SMILES validation and canonicalisation (RDKit)
  2. Condition string parsing (multi-solvent split)
  3. Temperature normalisation (text → float °C)
  4. Duration normalisation (text → integer seconds)
  5. Label vocabulary construction (top-N classes)

Reference:
  Hossain (2024) USPTO-LLM dataset — doi:10.5281/zenodo.14396156
  Temperature parsing rules follow Gao et al. (2018).
"""

import re
import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")
logger = logging.getLogger(__name__)


# ── Temperature keywords ──────────────────────────────────────
_RT_KEYWORDS = {"room", "rt", "r.t.", "r.t", "ambient", "r.t"}
_OVERNIGHT_SECONDS = 57_600   # 16 hours


class USPTOPreprocessor:
    """
    Preprocesses the raw USPTO-LLM CSV file into a clean
    DataFrame ready for fingerprinting and retrieval.

    Parameters
    ----------
    room_temp : float
        Celsius value assigned to room-temperature tokens.
    overnight_s : int
        Seconds assigned to 'overnight' duration tokens.
    vocab_size : int
        Top-N label vocabulary size for solvents and catalysts.
    null_label : str
        Placeholder string for missing/unknown conditions.
    seed : int
        Random seed for reproducible splits.
    """

    def __init__(
        self,
        room_temp: float = 25.0,
        overnight_s: int = 57_600,
        vocab_size: int = 20,
        null_label: str = "not specified",
        seed: int = 42,
    ):
        self.room_temp   = room_temp
        self.overnight_s = overnight_s
        self.vocab_size  = vocab_size
        self.null_label  = null_label
        self.seed        = seed

        # Built during fit()
        self.solvent_vocab:  list[str] = []
        self.catalyst_vocab: list[str] = []

    # ── Public API ────────────────────────────────────────────

    def fit_transform(
        self,
        csv_path: str,
        train_frac: float = 0.80,
        val_frac:   float = 0.10,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load, clean, and split the USPTO-LLM CSV.

        Returns
        -------
        df_train, df_val, df_test : DataFrames
            Each contains columns:
            smiles, solvent, catalyst, temp_num, temp_str,
            duration_s, n_reactants
        """
        logger.info("Loading %s …", csv_path)
        raw = pd.read_csv(csv_path)
        logger.info("Raw rows: %d", len(raw))

        df = self._step1_validate_smiles(raw)
        df = self._step2_parse_conditions(df)
        df = self._step3_normalise_temperature(df)
        df = self._step4_normalise_duration(df)

        # shuffle
        df = df.sample(frac=1, random_state=self.seed).reset_index(drop=True)

        n       = len(df)
        n_train = int(n * train_frac)
        n_val   = int(n * val_frac)

        df_train = df.iloc[:n_train].reset_index(drop=True)
        df_val   = df.iloc[n_train : n_train + n_val].reset_index(drop=True)
        df_test  = df.iloc[n_train + n_val :].reset_index(drop=True)

        self._step5_build_vocab(df_train)
        logger.info(
            "Split → train=%d  val=%d  test=%d",
            len(df_train), len(df_val), len(df_test),
        )
        return df_train, df_val, df_test

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply preprocessing to an already-loaded DataFrame."""
        df = self._step1_validate_smiles(df)
        df = self._step2_parse_conditions(df)
        df = self._step3_normalise_temperature(df)
        df = self._step4_normalise_duration(df)
        return df

    # ── Step 1: SMILES Validation ─────────────────────────────

    def _step1_validate_smiles(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Keep only rows with valid reaction SMILES (contains '>>').
        Canonicalise with RDKit (Sagawa & Kojima 2025).
        """
        mask = df["smiles"].str.contains(">>", na=False)
        df   = df[mask].copy()
        logger.info("After SMILES validation: %d rows (%.2f%% retained)",
                    len(df), 100 * len(df) / (len(df) + (~mask).sum()))

        df["smiles"] = df["smiles"].apply(self._canonicalise)
        df = df[df["smiles"].notna()].reset_index(drop=True)
        return df

    @staticmethod
    def _canonicalise(rxn_smiles: str) -> Optional[str]:
        """Canonicalise reactant and product SMILES separately."""
        try:
            parts = rxn_smiles.split(">>")
            if len(parts) != 2:
                return None
            rct_canon = ".".join(
                Chem.MolToSmiles(Chem.MolFromSmiles(s))
                for s in parts[0].split(".")
                if s and Chem.MolFromSmiles(s)
            )
            prd_canon = ".".join(
                Chem.MolToSmiles(Chem.MolFromSmiles(s))
                for s in parts[1].split(".")
                if s and Chem.MolFromSmiles(s)
            )
            if not rct_canon or not prd_canon:
                return None
            return f"{rct_canon}>>{prd_canon}"
        except Exception:
            return None

    # ── Step 2: Condition Parsing ─────────────────────────────

    def _step2_parse_conditions(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Split semicolon-delimited multi-solvent strings.
        Map NaN/empty to null_label (Gao et al. 2018).
        """
        df["solvent"]  = df.get("solvents",  pd.Series()).apply(
            lambda v: self._primary_label(v))
        df["catalyst"] = df.get("catalysts", pd.Series()).apply(
            lambda v: self._primary_label(v))
        return df

    def _primary_label(self, value) -> str:
        """Return primary (first) label from a semicolon-delimited string."""
        if pd.isna(value):
            return self.null_label
        s = str(value).strip()
        if s in ("", "nan", "None", "NaN"):
            return self.null_label
        # Split on semicolon and return first entry
        parts = [p.strip() for p in s.split(";") if p.strip()]
        return parts[0] if parts else self.null_label

    # ── Step 3: Temperature Normalisation ─────────────────────

    def _step3_normalise_temperature(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Rule-based text-to-float parser (Gao et al. 2018).
        Creates temp_num (float °C) and temp_str (original text).
        """
        col = df.get("temperature", pd.Series(dtype=str))
        df["temp_str"] = col.apply(lambda v: self._safe_str(v))
        df["temp_num"] = col.apply(lambda v: self._parse_temperature(v))
        return df

    def _parse_temperature(self, value) -> Optional[float]:
        if pd.isna(value):
            return None
        s = str(value).lower().strip()
        # Room temperature keywords
        if any(kw in s for kw in _RT_KEYWORDS):
            return self.room_temp
        # Extract numeric value
        m = re.search(r"(-?\d+\.?\d*)", s)
        if m:
            return float(m.group(1))
        return None

    # ── Step 4: Duration Normalisation ────────────────────────

    def _step4_normalise_duration(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Convert duration text to integer seconds.
        'overnight' → 57,600 s.
        """
        col = df.get("time_sec", df.get("time", pd.Series(dtype=str)))
        df["duration_s"] = col.apply(self._parse_duration)
        return df

    def _parse_duration(self, value) -> Optional[int]:
        if pd.isna(value):
            return None
        s = str(value).lower().strip()
        if "overnight" in s:
            return self.overnight_s
        m = re.search(r"(\d+)", s)
        return int(m.group(1)) if m else None

    # ── Step 5: Label Vocabulary ──────────────────────────────

    def _step5_build_vocab(self, df_train: pd.DataFrame) -> None:
        """
        Build top-N solvent and catalyst vocabularies
        from the training split (Gao et al. 2018).
        """
        self.solvent_vocab = (
            df_train["solvent"]
            .value_counts()
            .head(self.vocab_size)
            .index.tolist()
        )
        self.catalyst_vocab = (
            df_train["catalyst"]
            .value_counts()
            .head(self.vocab_size)
            .index.tolist()
        )
        logger.info(
            "Vocab: top-%d solvents cover %.1f%% | top-%d catalysts cover %.1f%%",
            self.vocab_size,
            100 * df_train["solvent"].isin(self.solvent_vocab).mean(),
            self.vocab_size,
            100 * df_train["catalyst"].isin(self.catalyst_vocab).mean(),
        )

    # ── Utilities ─────────────────────────────────────────────

    @staticmethod
    def _safe_str(value) -> str:
        if pd.isna(value):
            return "not specified"
        s = str(value).strip()
        return s if s not in ("", "nan", "None") else "not specified"

    def get_stats(self, df: pd.DataFrame) -> dict:
        """Return a summary statistics dictionary for a split."""
        return {
            "n_reactions":        len(df),
            "solvent_coverage":   (df["solvent"]  != self.null_label).mean(),
            "catalyst_coverage":  (df["catalyst"] != self.null_label).mean(),
            "temp_coverage":      df["temp_num"].notna().mean(),
            "unique_solvents":    df["solvent"].nunique(),
            "unique_catalysts":   df["catalyst"].nunique(),
            "avg_smiles_len":     df["smiles"].str.len().mean(),
        }
