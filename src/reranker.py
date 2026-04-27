"""
reranker.py
===========
332-dimensional chemistry-aware reranker for ChemRAG Stage 2.

Feature vector breakdown (Eq. 2 in the paper):
  [0:64]    product graph features
  [64:128]  reactant graph features
  [128:192] delta = product - reactant
  [192:224] reaction-centre features      (Yao et al. 2025 log-RRIM)
  [224:264] functional-group fingerprint  (Gao et al. 2018)
  [264:280] pharmacophore features        (Ertl et al. 2000)
  [280:300] reaction-type signature       (Zhu et al. 2025 Reacon)
  [300:316] electrophile/nucleophile      (Corey & Cheng 1989)
  [316:332] steric/strain features        (Bertz 1981)
  ─────────────────────────────────────────────────────────
  Total: 332 dims
"""

import logging
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs, Descriptors, rdMolDescriptors
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")
logger = logging.getLogger(__name__)

FEAT_DIM = 332   # total feature vector size


# ── SMARTS pattern dictionaries ───────────────────────────────

# Functional group patterns (→ solvent polarity signal, Gao 2018)
FG_SMARTS: Dict[str, str] = {
    "alcohol":         "[OX2H]",
    "phenol":          "[OX2H][cX3]",
    "carboxylic_acid": "[CX3](=O)[OX2H]",
    "primary_amine":   "[NX3H2]",
    "secondary_amine": "[NX3H1]",
    "amide":           "[NX3][CX3](=[OX1])",
    "ketone":          "[CX3H0](=[OX1])[#6]",
    "aldehyde":        "[CX3H1](=O)",
    "ester":           "[#6][CX3](=O)[OX2H0][#6]",
    "nitrile":         "[NX1]#[CX2]",
    "nitro":           "[NX3](=O)(=O)",
    "sulfonyl":        "[SX4](=O)(=O)",
    "alkene":          "[CX3]=[CX3]",
    "alkyne":          "[CX2]#[CX2]",
    "aromatic_ring":   "c1ccccc1",
    "alkyl_chloride":  "[CX4][Cl]",
    "alkyl_bromide":   "[CX4][Br]",
    "aryl_halide":     "[cX3][F,Cl,Br,I]",
    "phosphine":       "[PX3]",
    "boronate":        "[BX3]",
    "silyl_ether":     "[Si][OX2]",
    "epoxide":         "C1CO1",
    "pyridine":        "n1ccccc1",
    "piperidine":      "C1CCNCC1",
    "morpholine":      "C1COCCN1",
    "triazole":        "c1nnn[nH]1",
    "oxazole":         "c1cocn1",
    "imidazole":       "c1cnc[nH]1",
    "thiophene":       "c1ccsc1",
    "indole":          "c1ccc2[nH]ccc2c1",
    "benzimidazole":   "c1ccc2ncnc2c1",
    "boc_group":       "CC(C)(C)OC(=O)",
    "lactam":          "[NX3][CX3](=O)[CX4]",
    "pyrimidine":      "c1cnccn1",
    "purine":          "c1ncnc2ncnc12",
    "quinoline":       "c1ccc2ncccc2c1",
    "sulfonamide":     "[NX3][SX4](=O)(=O)",
    "urea":            "[NX3][CX3](=[OX1])[NX3]",
    "carbamate":       "[NX3][CX3](=[OX1])[OX2]",
    "anhydride":       "[CX3](=[OX1])[OX2][CX3](=[OX1])",
    "acyl_chloride":   "[CX3](=[OX1])[Cl]",
}

# Reaction-type SMARTS patterns (→ catalyst class, Reacon 2025)
RT_SMARTS: Dict[str, str] = {
    "suzuki":             "[cX3][BX3]",
    "buchwald_hartwig":   "[cX3][Br,I]",
    "amide_formation":    "[CX3](=O)[OX2H]",
    "esterification":     "[CX3](=O)[OX2H]",
    "reductive_amination":"[CX3H1](=O)",
    "wittig":             "[PX3]",
    "nitro_reduction":    "[NX3](=O)(=O)",
    "boc_protection":     "[NX3H]",
    "silyl_protection":   "[OX2H]",
    "alcohol_oxidation":  "[CX4][OX2H]",
    "grignard":           "[MgX2]",
    "sonogashira":        "[CX2]#[CX2]",
    "diels_alder":        "[CX3]=[CX3][CX3]=[CX3]",
    "halogenation":       "[Cl,Br,I][CX4]",
    "acylation":          "[CX3](=O)[Cl,Br]",
    "heck":               "[CX3]=[CX3]",
    "negishi":            "[ZnX2]",
    "stille":             "[SnX4]",
    "suzuki_boronate":    "B1OC(C)(C)C(C)(C)O1",
    "cbz_protection":     "c1ccccc1COC(=O)",
}


def _compile_patterns(smarts_dict: Dict[str, str]) -> Dict[str, Chem.Mol]:
    """Pre-compile SMARTS patterns for fast matching."""
    compiled = {}
    for name, smarts in smarts_dict.items():
        pat = Chem.MolFromSmarts(smarts)
        if pat:
            compiled[name] = pat
    return compiled


_FG_PATTERNS = _compile_patterns(FG_SMARTS)
_RT_PATTERNS = _compile_patterns(RT_SMARTS)
FG_KEYS      = list(_FG_PATTERNS.keys())
RT_KEYS      = list(_RT_PATTERNS.keys())


# ── ChemistryReranker ─────────────────────────────────────────

class ChemistryReranker:
    """
    Computes 332-dim chemistry-aware feature vectors for
    reaction SMILES and reranks FAISS candidate lists.

    Parameters
    ----------
    weights : dict, optional
        Scoring weights for each feature block.
        Must sum to 1.0.  Defaults from the paper (Eq. 3).
    """

    DEFAULT_WEIGHTS = {
        "drfp":   0.35,
        "struct": 0.25,
        "rc":     0.20,
        "fg":     0.12,
        "rt":     0.08,
    }

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        self.weights = weights or self.DEFAULT_WEIGHTS
        w_sum = sum(self.weights.values())
        assert abs(w_sum - 1.0) < 1e-6, f"Weights must sum to 1.0, got {w_sum}"

    # ── Public API ────────────────────────────────────────────

    def featurise(self, rxn_smiles: str) -> np.ndarray:
        """
        Compute the full 332-dim feature vector for one reaction.

        Returns np.ndarray of shape (332,), dtype float32.
        """
        try:
            parts     = rxn_smiles.split(">>")
            reactants = parts[0].strip()
            products  = parts[1].strip() if len(parts) > 1 else ""

            prod_mol   = Chem.MolFromSmiles(products.split(".")[0])
            react_mols = [
                Chem.MolFromSmiles(s)
                for s in reactants.split(".")
                if s and Chem.MolFromSmiles(s)
            ]

            # ── Blocks 1-3: Structural (192-dim) ──────────────
            f_prod  = self._mol_feats(prod_mol)
            f_rct   = (
                np.mean([self._mol_feats(m) for m in react_mols], axis=0)
                if react_mols
                else np.zeros(64, dtype=np.float32)
            )
            delta   = f_prod - f_rct

            # ── Block 4: Reaction centre (32-dim) ─────────────
            f_rc = self._reaction_centre(reactants, products)

            # ── Block 5: Functional groups (40-dim) ──────────
            f_fg = self._functional_groups(prod_mol)

            # ── Block 6: Pharmacophore (16-dim) ───────────────
            f_ph = self._pharmacophore(prod_mol)

            # ── Block 7: Reaction type (20-dim) ───────────────
            f_rt = self._reaction_type(reactants, products)

            # ── Block 8: Polarity (16-dim) ────────────────────
            f_pol = self._polarity(prod_mol)

            # ── Block 9: Steric (16-dim) ──────────────────────
            f_st = self._steric(prod_mol)

            return np.concatenate(
                [f_prod, f_rct, delta, f_rc, f_fg, f_ph, f_rt, f_pol, f_st]
            ).astype(np.float32)

        except Exception as exc:
            logger.debug("featurise failed for '%s': %s", rxn_smiles[:60], exc)
            return np.zeros(FEAT_DIM, dtype=np.float32)

    def rerank(
        self,
        query_smiles:   str,
        candidates:     List[dict],
        faiss_distances: np.ndarray,
        top_k:          int = 10,
    ) -> List[dict]:
        """
        Rerank a list of candidate dicts using chemistry-aware scores.

        Parameters
        ----------
        query_smiles    : reaction SMILES of the query
        candidates      : list of dicts, each with key 'smiles' and
                          condition fields (solvent, catalyst, temp_num)
        faiss_distances : L2 distances from FAISS (same order as candidates)
        top_k           : how many to return

        Returns
        -------
        List of candidate dicts sorted by combined_score descending.
        """
        q_feat   = self.featurise(query_smiles)
        q_struct = q_feat[0:192]
        q_rc     = q_feat[192:224]
        q_fg     = q_feat[224:264]
        q_rt     = q_feat[280:300]

        max_dist = faiss_distances.max() + 1e-8

        scored = []
        for cand, dist in zip(candidates, faiss_distances):
            delta_drfp = 1.0 - float(dist) / max_dist

            c_feat   = self.featurise(cand["smiles"])
            c_struct = c_feat[0:192]
            c_rc     = c_feat[192:224]
            c_fg     = c_feat[224:264]
            c_rt     = c_feat[280:300]

            score = (
                self.weights["drfp"]   * delta_drfp
                + self.weights["struct"] * self._cosine(q_struct, c_struct)
                + self.weights["rc"]     * self._cosine(q_rc,     c_rc)
                + self.weights["fg"]     * self._cosine(q_fg,     c_fg)
                + self.weights["rt"]     * self._cosine(q_rt,     c_rt)
            )
            cand = dict(cand)
            cand["combined_score"] = round(float(score), 4)
            cand["drfp_score"]     = round(float(delta_drfp), 4)
            scored.append(cand)

        scored.sort(key=lambda x: x["combined_score"], reverse=True)
        return scored[:top_k]

    # ── Block computations ────────────────────────────────────

    @staticmethod
    def _mol_feats(mol) -> np.ndarray:
        """64-dim molecular feature vector."""
        if mol is None:
            return np.zeros(64, dtype=np.float32)
        f = []
        na = mol.GetNumAtoms() or 1
        ac = Counter(a.GetAtomicNum() for a in mol.GetAtoms())
        for z in [6, 7, 8, 9, 15, 16, 17, 35, 53]:
            f.append(ac.get(z, 0) / na)
        nb = mol.GetNumBonds() or 1
        bc = Counter(str(b.GetBondTypeAsDouble()) for b in mol.GetBonds())
        for bt in ["1.0", "1.5", "2.0", "3.0"]:
            f.append(bc.get(bt, 0) / nb)
        ri = mol.GetRingInfo()
        f += [ri.NumRings() / 10.0,
              ri.NumAromaticRings() / 10.0,
              sum(1 for a in mol.GetAtoms() if a.GetIsAromatic()) / na]
        try:
            f += [
                rdMolDescriptors.CalcExactMolWt(mol)        / 500.0,
                rdMolDescriptors.CalcTPSA(mol)               / 200.0,
                rdMolDescriptors.CalcFractionCSP3(mol),
                rdMolDescriptors.CalcNumHBD(mol)             / 10.0,
                rdMolDescriptors.CalcNumHBA(mol)             / 10.0,
                rdMolDescriptors.CalcNumRotatableBonds(mol)  / 20.0,
                rdMolDescriptors.CalcNumHeterocycles(mol)    / 10.0,
                rdMolDescriptors.CalcNumAromaticRings(mol)   / 10.0,
            ]
        except Exception:
            f += [0.0] * 8
        try:
            fp  = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=32)
            arr = np.zeros(32, dtype=np.float32)
            DataStructs.ConvertToNumpyArray(fp, arr)
            f.extend(arr.tolist())
        except Exception:
            f += [0.0] * 32
        return np.array(f[:64], dtype=np.float32)

    @staticmethod
    def _reaction_centre(reactants: str, products: str) -> np.ndarray:
        """
        32-dim reaction-centre features.
        Bond-type counts broken/formed (Yao et al. 2025 log-RRIM).
        No atom mapping required.
        """
        feat = np.zeros(32, dtype=np.float32)
        try:
            def bond_multiset(smiles_str):
                d = {}
                for smi in smiles_str.split("."):
                    mol = Chem.MolFromSmiles(smi)
                    if mol is None:
                        continue
                    for b in mol.GetBonds():
                        a1 = mol.GetAtomWithIdx(b.GetBeginAtomIdx()).GetAtomicNum()
                        a2 = mol.GetAtomWithIdx(b.GetEndAtomIdx()).GetAtomicNum()
                        key = (min(a1, a2), max(a1, a2),
                               b.GetBondTypeAsDouble())
                        d[key] = d.get(key, 0) + 1
                return d

            rb = bond_multiset(reactants)
            pb = bond_multiset(products)

            broken = formed = 0
            broken_s = broken_d = broken_t = broken_a = 0
            formed_s = formed_d = formed_t = formed_a = 0

            for key in set(rb) | set(pb):
                diff = pb.get(key, 0) - rb.get(key, 0)
                bt   = key[2]
                if diff < 0:
                    n = abs(diff)
                    broken += n
                    if bt == 1.0: broken_s += n
                    elif bt == 2.0: broken_d += n
                    elif bt == 3.0: broken_t += n
                    elif bt == 1.5: broken_a += n
                elif diff > 0:
                    formed += diff
                    if bt == 1.0: formed_s += diff
                    elif bt == 2.0: formed_d += diff
                    elif bt == 3.0: formed_t += diff
                    elif bt == 1.5: formed_a += diff

            norm = max(broken + formed, 1)
            feat[0]  = broken_s / norm
            feat[1]  = broken_d / norm
            feat[2]  = broken_t / norm
            feat[3]  = broken_a / norm
            feat[4]  = formed_s / norm
            feat[5]  = formed_d / norm
            feat[6]  = formed_t / norm
            feat[7]  = formed_a / norm
            feat[8]  = min(broken / 10.0, 1.0)
            feat[9]  = min(formed / 10.0, 1.0)
            feat[10] = min((broken + formed) / 20.0, 1.0)
        except Exception:
            pass
        return feat

    @staticmethod
    def _functional_groups(mol) -> np.ndarray:
        """
        40-dim functional-group fingerprint.
        SMARTS match counts normalised to [0,1].
        Motivated by Gao et al. 2018: FGs determine solvent polarity.
        """
        feat = np.zeros(40, dtype=np.float32)
        if mol is None:
            return feat
        for i, (name, pat) in enumerate(list(_FG_PATTERNS.items())[:40]):
            try:
                if mol.HasSubstructMatch(pat):
                    n = len(mol.GetSubstructMatches(pat))
                    feat[i] = min(n / 3.0, 1.0)
            except Exception:
                pass
        return feat

    @staticmethod
    def _pharmacophore(mol) -> np.ndarray:
        """
        16-dim pharmacophore vector.
        HBD/HBA, charge, aromaticity, LogP, heteroatom content.
        Based on Ertl et al. 2000 TPSA formalism.
        """
        feat = np.zeros(16, dtype=np.float32)
        if mol is None:
            return feat
        try:
            na = mol.GetNumAtoms() or 1
            feat[0]  = rdMolDescriptors.CalcNumHBD(mol) / 10.0
            feat[1]  = rdMolDescriptors.CalcNumHBA(mol) / 10.0
            feat[2]  = sum(1 for a in mol.GetAtoms() if a.GetFormalCharge() > 0) / na
            feat[3]  = sum(1 for a in mol.GetAtoms() if a.GetFormalCharge() < 0) / na
            feat[4]  = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic()) / na
            feat[5]  = rdMolDescriptors.CalcNumAromaticRings(mol) / 5.0
            feat[6]  = rdMolDescriptors.CalcTPSA(mol) / 200.0
            feat[7]  = Descriptors.MolLogP(mol) / 10.0
            feat[8]  = rdMolDescriptors.CalcNumAliphaticRings(mol) / 5.0
            feat[9]  = rdMolDescriptors.CalcNumHeterocycles(mol) / 5.0
            feat[10] = sum(1 for a in mol.GetAtoms()
                           if a.GetFormalCharge() != 0) / na
            hals = sum(1 for a in mol.GetAtoms()
                       if a.GetAtomicNum() in [9, 17, 35, 53])
            feat[11] = hals / na
            metals = sum(1 for a in mol.GetAtoms()
                         if a.GetAtomicNum() in
                         [3,11,12,19,20,24,25,26,27,28,29,30,46,47,78,79,80])
            feat[12] = min(metals / 3.0, 1.0)
            feat[13] = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 15) / na
            feat[14] = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 16) / na
            feat[15] = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 5)  / na
        except Exception:
            pass
        return feat

    @staticmethod
    def _reaction_type(reactants: str, products: str) -> np.ndarray:
        """
        20-dim reaction-type SMARTS flags.
        Maps near-bijectively to catalyst class (Zhu et al. 2025 Reacon).
        """
        feat = np.zeros(20, dtype=np.float32)
        try:
            combined = None
            for smi in (reactants + "." + products).split("."):
                mol = Chem.MolFromSmiles(smi)
                if mol:
                    combined = mol if combined is None else Chem.CombineMols(combined, mol)
            if combined is None:
                return feat
            for i, (name, pat) in enumerate(list(_RT_PATTERNS.items())[:20]):
                try:
                    if combined.HasSubstructMatch(pat):
                        feat[i] = 1.0
                except Exception:
                    pass
        except Exception:
            pass
        return feat

    @staticmethod
    def _polarity(mol) -> np.ndarray:
        """
        16-dim electrophile/nucleophile polarity features.
        EWG/EDG counts after Corey & Cheng (1989).
        """
        feat = np.zeros(16, dtype=np.float32)
        if mol is None:
            return feat
        try:
            na = mol.GetNumAtoms() or 1

            elec = sum(
                1 for a in mol.GetAtoms()
                if a.GetAtomicNum() == 6 and (
                    any(b.GetBondTypeAsDouble() == 2.0 and
                        mol.GetAtomWithIdx(
                            b.GetOtherAtomIdx(a.GetIdx())).GetAtomicNum() == 8
                        for b in a.GetBonds())
                    or any(mol.GetAtomWithIdx(
                               b.GetOtherAtomIdx(a.GetIdx())
                           ).GetAtomicNum() in [17, 35, 53]
                           for b in a.GetBonds())
                    or a.GetFormalCharge() > 0
                )
            )
            nucl = sum(
                1 for a in mol.GetAtoms()
                if (a.GetAtomicNum() == 7 and a.GetFormalCharge() <= 0)
                or (a.GetAtomicNum() == 8 and a.GetTotalValence() <= 2)
                or (a.GetAtomicNum() == 6 and a.GetFormalCharge() < 0)
            )
            feat[0] = min(elec / na, 1.0)
            feat[1] = min(nucl / na, 1.0)
            feat[2] = min((elec + nucl) / na, 1.0)
            feat[3] = abs(elec - nucl) / na

            ewg_smarts = ["[NX3](=O)(=O)", "[CX3](F)(F)F",
                          "[CX3](=O)", "[SX4](=O)(=O)"]
            n_ewg = 0
            for sma in ewg_smarts:
                pat = Chem.MolFromSmarts(sma)
                if pat and mol.HasSubstructMatch(pat):
                    n_ewg += len(mol.GetSubstructMatches(pat))
            feat[4] = min(n_ewg / 3.0, 1.0)

            edg_smarts = ["[NX3H2]", "[OX2H]", "[OX2H0][c]", "[CX4H3]"]
            n_edg = 0
            for sma in edg_smarts:
                pat = Chem.MolFromSmarts(sma)
                if pat and mol.HasSubstructMatch(pat):
                    n_edg += len(mol.GetSubstructMatches(pat))
            feat[5] = min(n_edg / 3.0, 1.0)
            feat[6] = (n_ewg - n_edg) / max(n_ewg + n_edg + 1, 1)
        except Exception:
            pass
        return feat

    @staticmethod
    def _steric(mol) -> np.ndarray:
        """
        16-dim steric/strain features.
        Quaternary carbons, stereocentres, Bertz complexity (Bertz 1981).
        """
        feat = np.zeros(16, dtype=np.float32)
        if mol is None:
            return feat
        try:
            na = mol.GetNumAtoms() or 1
            quat = sum(
                1 for a in mol.GetAtoms()
                if a.GetAtomicNum() == 6
                and a.GetTotalDegree() == 4
                and a.GetTotalNumHs() == 0
            )
            feat[0] = quat / na
            feat[1] = rdMolDescriptors.CalcNumAtomStereoCenters(mol) / na
            ri      = mol.GetRingInfo()
            feat[2] = ri.NumRings() / 10.0
            ring_at = set(a for ring in ri.AtomRings() for a in ring)
            feat[3] = len(ring_at) / na
            bridgehead = sum(
                1 for a in mol.GetAtoms()
                if ri.NumAtomRings(a.GetIdx()) >= 2
            )
            feat[4]  = bridgehead / na
            feat[5]  = rdMolDescriptors.CalcNumSpiroAtoms(mol) / na
            feat[6]  = rdMolDescriptors.CalcNumBridgeheadAtoms(mol) / na
            feat[7]  = min(Descriptors.BertzCT(mol) / 1000.0, 1.0)
            tert = sum(
                1 for a in mol.GetAtoms()
                if a.GetAtomicNum() == 6 and a.GetTotalDegree() == 4
            )
            feat[8] = tert / na
            feat[9] = min(
                rdMolDescriptors.CalcNumUnspecifiedAtomStereoCenters(mol) / 5.0,
                1.0
            )
        except Exception:
            pass
        return feat

    # ── Similarity ────────────────────────────────────────────

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity, clipped to [0, 1]."""
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na > 0 and nb > 0:
            return max(0.0, float(np.dot(a, b) / (na * nb)))
        return 0.0
