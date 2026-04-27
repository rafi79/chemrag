"""
faiss_index.py
==============
Build, save, load, and query a FAISS IVF-Flat index
for reaction fingerprint retrieval.

Reference:
  Johnson, Douze, Jégou — IEEE Trans. Big Data 2021
  "Billion-scale similarity search with GPUs"
"""

import logging
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import faiss

logger = logging.getLogger(__name__)


class FAISSIndex:
    """
    Wraps a FAISS IVFFlat index for fast approximate nearest-neighbour
    search over reaction fingerprints.

    Parameters
    ----------
    dim : int
        Fingerprint dimensionality.
    n_list : int
        Number of Voronoi cells (clusters). Typical: 512 for 200K vecs.
    n_probe : int
        Number of cells searched per query. Typical: 32.
    use_gpu : bool
        Move index to GPU if True (requires faiss-gpu).
    gpu_id : int
        GPU device id.
    """

    def __init__(
        self,
        dim:     int  = 2048,
        n_list:  int  = 512,
        n_probe: int  = 32,
        use_gpu: bool = False,
        gpu_id:  int  = 0,
    ):
        self.dim     = dim
        self.n_list  = n_list
        self.n_probe = n_probe
        self.use_gpu = use_gpu
        self.gpu_id  = gpu_id

        self._index: faiss.Index = None
        self._on_gpu: bool       = False

    # ── Build ─────────────────────────────────────────────────

    def build(self, vectors: np.ndarray) -> None:
        """
        Build the IVF-Flat index from a (N, dim) float32 array.

        For N < 5000 falls back to exact Flat index (no clustering needed).
        """
        vectors = self._ensure_float32(vectors)
        n, d    = vectors.shape
        assert d == self.dim, f"Expected dim={self.dim}, got {d}"

        logger.info("Building FAISS index: %d vectors, dim=%d", n, d)

        if n < 5_000:
            logger.info("Small dataset → using exact IndexFlatL2")
            self._index = faiss.IndexFlatL2(d)
        else:
            quantizer   = faiss.IndexFlatL2(d)
            self._index = faiss.IndexIVFFlat(
                quantizer, d, self.n_list, faiss.METRIC_L2
            )
            logger.info("Training IVF quantizer …")
            self._index.train(vectors)

        if self.use_gpu:
            self._move_to_gpu()

        self._index.add(vectors)
        self._index.nprobe = self.n_probe
        logger.info("Index built. Total vectors: %d", self._index.ntotal)

    # ── Search ────────────────────────────────────────────────

    def search(
        self,
        query: np.ndarray,
        top_k: int = 50,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Search for top_k nearest neighbours.

        Parameters
        ----------
        query : np.ndarray of shape (dim,) or (1, dim)
        top_k : int

        Returns
        -------
        distances : np.ndarray shape (1, top_k)
        indices   : np.ndarray shape (1, top_k)
        """
        if self._index is None:
            raise RuntimeError("Index not built. Call build() or load() first.")

        q = self._ensure_float32(query)
        if q.ndim == 1:
            q = q.reshape(1, -1)

        distances, indices = self._index.search(q, top_k)
        return distances, indices

    def search_batch(
        self,
        queries: np.ndarray,
        top_k:   int = 50,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Batch search for (N, dim) query matrix."""
        queries = self._ensure_float32(queries)
        return self._index.search(queries, top_k)

    # ── Save / Load ───────────────────────────────────────────

    def save(self, path: str) -> None:
        """Save index to disk."""
        if self._index is None:
            raise RuntimeError("No index to save.")
        if self._on_gpu:
            cpu_idx = faiss.index_gpu_to_cpu(self._index)
        else:
            cpu_idx = self._index
        faiss.write_index(cpu_idx, str(path))
        logger.info("Index saved → %s", path)

    def load(self, path: str) -> None:
        """Load index from disk."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Index file not found: {path}")
        self._index = faiss.read_index(str(path))
        self._index.nprobe = self.n_probe
        if self.use_gpu:
            self._move_to_gpu()
        logger.info("Index loaded ← %s  (%d vectors)", path, self._index.ntotal)

    # ── GPU helpers ───────────────────────────────────────────

    def _move_to_gpu(self) -> None:
        try:
            res             = faiss.StandardGpuResources()
            self._index     = faiss.index_cpu_to_gpu(res, self.gpu_id, self._index)
            self._on_gpu    = True
            logger.info("Index moved to GPU %d", self.gpu_id)
        except AttributeError:
            logger.warning(
                "faiss-gpu not available; using CPU index. "
                "Install faiss-gpu for GPU acceleration."
            )

    # ── Utility ───────────────────────────────────────────────

    @staticmethod
    def _ensure_float32(arr: np.ndarray) -> np.ndarray:
        arr = np.asarray(arr)
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32)
        return np.ascontiguousarray(arr)

    @property
    def ntotal(self) -> int:
        """Number of indexed vectors."""
        return self._index.ntotal if self._index else 0

    def __repr__(self) -> str:
        return (
            f"FAISSIndex(dim={self.dim}, n_list={self.n_list}, "
            f"n_probe={self.n_probe}, ntotal={self.ntotal})"
        )
