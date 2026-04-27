"""
fingerprints.py
===============
Fingerprint encoding for reaction SMILES.

Supported encoders:
  - DRFP  (Probst et al., Digital Discovery 2022)
  - Morgan product fingerprint   (Morgan 1965)
  - Morgan product + reactant concatenated

All encoders return float32 numpy arrays suitable for FAISS.
"""

import logging
from typing import List, Optional

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
from rdkit import RDLogger
from tqdm import tqdm

RDLogger.DisableLog("rdApp.*")
logger = logging.getLogger(__name__)


class FingerprintEncoder:
    """
    Encodes reaction SMILES as fixed-length float32 vectors.

    Parameters
    ----------
    fp_type : str
        One of 'drfp', 'morgan_product', 'morgan_concat'.
    drfp_dim : int
        DRFP fingerprint length (default 2048, Probst 2022).
    drfp_radius : int
        DRFP substructure radius (default 3, Probst 2022).
    morgan_bits : int
        Morgan fingerprint bits per molecule (default 1024).
    morgan_radius : int
        Morgan fingerprint radius (default 2, Morgan 1965).
    """

    FP_TYPES = ("drfp", "morgan_product", "morgan_concat")

    def __init__(
        self,
        fp_type:      str = "drfp",
        drfp_dim:     int = 2048,
        drfp_radius:  int = 3,
        morgan_bits:  int = 1024,
        morgan_radius: int = 2,
    ):
        if fp_type not in self.FP_TYPES:
            raise ValueError(f"fp_type must be one of {self.FP_TYPES}")

        self.fp_type       = fp_type
        self.drfp_dim      = drfp_dim
        self.drfp_radius   = drfp_radius
        self.morgan_bits   = morgan_bits
        self.morgan_radius = morgan_radius

        # Output dimensionality
        if fp_type == "drfp":
            self.dim = drfp_dim
        elif fp_type == "morgan_product":
            self.dim = morgan_bits
        else:   # morgan_concat
            self.dim = morgan_bits * 2

        # Lazy-load DRFP encoder
        self._drfp_encoder = None

    # ── Public API ────────────────────────────────────────────

    def encode_single(self, smiles: str) -> np.ndarray:
        """Encode one reaction SMILES → float32 vector."""
        if self.fp_type == "drfp":
            return self._drfp_single(smiles)
        elif self.fp_type == "morgan_product":
            return self._morgan_product(smiles)
        else:
            return self._morgan_concat(smiles)

    def encode_batch(
        self,
        smiles_list: List[str],
        batch_size:  int = 1000,
        desc:        str = "Encoding",
    ) -> np.ndarray:
        """
        Encode a list of reaction SMILES → (N, dim) float32 array.

        Parameters
        ----------
        smiles_list : list of str
        batch_size  : int  (only used for DRFP batching)
        desc        : str  (tqdm description)

        Returns
        -------
        np.ndarray of shape (N, self.dim), dtype float32
        """
        n = len(smiles_list)
        out = np.zeros((n, self.dim), dtype=np.float32)

        if self.fp_type == "drfp":
            out = self._drfp_batch(smiles_list, batch_size, desc)
        else:
            for i, smi in enumerate(tqdm(smiles_list, desc=desc)):
                out[i] = self.encode_single(smi)

        logger.info("Encoded %d reactions → shape %s", n, out.shape)
        return out

    # ── DRFP ─────────────────────────────────────────────────

    def _load_drfp(self):
        if self._drfp_encoder is None:
            try:
                from drfp import DrfpEncoder
                self._drfp_encoder = DrfpEncoder
            except ImportError:
                raise ImportError(
                    "Install drfp: pip install drfp"
                )
        return self._drfp_encoder

    def _drfp_single(self, smiles: str) -> np.ndarray:
        """Single DRFP encoding (Probst et al. 2022)."""
        DrfpEncoder = self._load_drfp()
        try:
            fp = DrfpEncoder.encode(
                [smiles],
                n_folded_length=self.drfp_dim,
                radius=self.drfp_radius,
                rings=True,
            )[0]
            return fp.astype(np.float32)
        except Exception:
            return np.zeros(self.drfp_dim, dtype=np.float32)

    def _drfp_batch(
        self,
        smiles_list: List[str],
        batch_size:  int,
        desc:        str,
    ) -> np.ndarray:
        """Batched DRFP encoding with fallback per-item on error."""
        DrfpEncoder = self._load_drfp()
        n   = len(smiles_list)
        out = np.zeros((n, self.drfp_dim), dtype=np.float32)

        for start in tqdm(range(0, n, batch_size), desc=desc):
            batch = smiles_list[start : start + batch_size]
            try:
                fps = DrfpEncoder.encode(
                    batch,
                    n_folded_length=self.drfp_dim,
                    radius=self.drfp_radius,
                    rings=True,
                )
                out[start : start + len(fps)] = np.array(fps, dtype=np.float32)
            except Exception:
                # fall back to per-item encoding
                for j, smi in enumerate(batch):
                    out[start + j] = self._drfp_single(smi)

        return out

    # ── Morgan ────────────────────────────────────────────────

    def _smiles_to_morgan(self, smi: str) -> np.ndarray:
        """Morgan fingerprint for one SMILES string (Morgan 1965)."""
        try:
            mol = Chem.MolFromSmiles(smi.split(".")[0])
            if mol is None:
                return np.zeros(self.morgan_bits, dtype=np.float32)
            fp  = AllChem.GetMorganFingerprintAsBitVect(
                mol, radius=self.morgan_radius, nBits=self.morgan_bits
            )
            arr = np.zeros(self.morgan_bits, dtype=np.float32)
            DataStructs.ConvertToNumpyArray(fp, arr)
            return arr
        except Exception:
            return np.zeros(self.morgan_bits, dtype=np.float32)

    def _morgan_product(self, smiles: str) -> np.ndarray:
        """Product-only Morgan fingerprint."""
        try:
            product = smiles.split(">>")[1]
        except IndexError:
            product = smiles
        return self._smiles_to_morgan(product)

    def _morgan_concat(self, smiles: str) -> np.ndarray:
        """
        Product + reactant Morgan fingerprints concatenated.
        Captures both sides of the transformation (Probst 2022).
        """
        try:
            parts    = smiles.split(">>")
            reactant = parts[0]
            product  = parts[1] if len(parts) > 1 else ""
        except Exception:
            reactant = product = ""

        fp_prod = self._smiles_to_morgan(product)
        fp_rct  = self._smiles_to_morgan(reactant)
        return np.concatenate([fp_prod, fp_rct]).astype(np.float32)

    # ── Info ─────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"FingerprintEncoder(type={self.fp_type}, "
            f"dim={self.dim})"
        )
