"""Atom, bond, and Morgan-fingerprint featurization.

Atom and bond categories are one-hot encoded. The final bin of each
categorical block is an explicit unknown/other class. Boolean properties
are stored as a single 0/1 bit. Hydrogens are not added as nodes; the total
hydrogen count is an atom feature.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ELEMENTS: tuple[str, ...] = ("H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I")
DEGREE_BINS: tuple[object, ...] = (0, 1, 2, 3, 4, 5, "other")
CHARGE_BINS: tuple[object, ...] = (-2, -1, 0, 1, 2, "other")
HYDROGEN_BINS: tuple[object, ...] = (0, 1, 2, 3, 4, "other")
VALENCE_BINS: tuple[object, ...] = (0, 1, 2, 3, 4, 5, 6, "other")
HYBRIDIZATIONS: tuple[Chem.rdchem.HybridizationType, ...] = (
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
)
CHIRAL_TAGS: tuple[Chem.rdchem.ChiralType, ...] = (
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
)
BOND_TYPES: tuple[Chem.rdchem.BondType, ...] = (
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
)
BOND_STEREOS: tuple[Chem.rdchem.BondStereo, ...] = (
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOANY,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
    Chem.rdchem.BondStereo.STEREOCIS,
    Chem.rdchem.BondStereo.STEREOTRANS,
)

ATOM_SPEC: tuple[tuple[str, int], ...] = (
    ("atomic_number", len(ELEMENTS) + 1),
    ("degree", len(DEGREE_BINS)),
    ("formal_charge", len(CHARGE_BINS)),
    ("total_hydrogens", len(HYDROGEN_BINS)),
    ("explicit_valence", len(VALENCE_BINS)),
    ("hybridization", len(HYBRIDIZATIONS) + 1),
    ("aromatic", 1),
    ("in_ring", 1),
    ("chirality", len(CHIRAL_TAGS) + 1),
)
BOND_SPEC: tuple[tuple[str, int], ...] = (
    ("bond_type", len(BOND_TYPES) + 1),
    ("conjugated", 1),
    ("in_ring", 1),
    ("stereo", len(BOND_STEREOS) + 1),
)
ATOM_FEATURE_DIM = sum(dim for _, dim in ATOM_SPEC)
BOND_FEATURE_DIM = sum(dim for _, dim in BOND_SPEC)


@dataclass
class MoleculeGraph:
    x: np.ndarray
    edge_index: np.ndarray
    edge_attr: np.ndarray
    fingerprint: np.ndarray
    scaffold: str
    n_atoms: int


def atom_feature_spec() -> tuple[tuple[str, int], ...]:
    return ATOM_SPEC


def bond_feature_spec() -> tuple[tuple[str, int], ...]:
    return BOND_SPEC


def _one_hot(value: object, choices: tuple[object, ...] | list[object]) -> list[float]:
    vector = [0.0] * len(choices)
    vector[list(choices).index(value)] = 1.0
    return vector


def _explicit_valence(atom: Chem.Atom) -> int | None:
    try:
        return int(atom.GetValence(Chem.ValenceType.EXPLICIT))
    except Exception:
        try:
            return int(atom.GetExplicitValence())
        except Exception:
            return None


def featurize_atom(atom: Chem.Atom) -> list[float]:
    symbol = atom.GetSymbol()
    degree = atom.GetDegree()
    charge = atom.GetFormalCharge()
    hydrogens = atom.GetTotalNumHs()
    valence = _explicit_valence(atom)
    hybridization = atom.GetHybridization()
    chirality = atom.GetChiralTag()
    vector: list[float] = []
    vector += _one_hot(symbol if symbol in ELEMENTS else "other", ELEMENTS + ("other",))
    vector += _one_hot(degree if degree <= 5 else "other", DEGREE_BINS)
    vector += _one_hot(charge if charge in (-2, -1, 0, 1, 2) else "other", CHARGE_BINS)
    vector += _one_hot(hydrogens if hydrogens <= 4 else "other", HYDROGEN_BINS)
    vector += _one_hot(
        valence if valence is not None and 0 <= valence <= 6 else "other",
        VALENCE_BINS,
    )
    vector += _one_hot(
        hybridization if hybridization in HYBRIDIZATIONS else "other",
        HYBRIDIZATIONS + ("other",),
    )
    vector.append(1.0 if atom.GetIsAromatic() else 0.0)
    vector.append(1.0 if atom.IsInRing() else 0.0)
    vector += _one_hot(chirality if chirality in CHIRAL_TAGS else "other", CHIRAL_TAGS + ("other",))
    if len(vector) != ATOM_FEATURE_DIM:
        raise RuntimeError(f"Atom feature width {len(vector)} != {ATOM_FEATURE_DIM}")
    return vector


def featurize_bond(bond: Chem.Bond) -> list[float]:
    bond_type = bond.GetBondType()
    stereo = bond.GetStereo()
    vector: list[float] = []
    vector += _one_hot(bond_type if bond_type in BOND_TYPES else "other", BOND_TYPES + ("other",))
    vector.append(1.0 if bond.GetIsConjugated() else 0.0)
    vector.append(1.0 if bond.IsInRing() else 0.0)
    vector += _one_hot(stereo if stereo in BOND_STEREOS else "other", BOND_STEREOS + ("other",))
    if len(vector) != BOND_FEATURE_DIM:
        raise RuntimeError(f"Bond feature width {len(vector)} != {BOND_FEATURE_DIM}")
    return vector


def murcko_scaffold_from_mol(mol: Chem.Mol, include_chirality: bool = False) -> str:
    """Bemis–Murcko scaffold SMILES. Acyclic molecules return an empty string."""

    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=include_chirality)
    return scaffold or ""


def morgan_fingerprint(
    mol: Chem.Mol,
    *,
    radius: int,
    n_bits: int,
    use_chirality: bool,
) -> np.ndarray:
    bitvect = AllChem.GetMorganFingerprintAsBitVect(
        mol,
        radius,
        nBits=n_bits,
        useChirality=use_chirality,
    )
    array = np.zeros((n_bits,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(bitvect, array)
    return array


def featurize_molecule(
    smiles: str,
    *,
    radius: int = 2,
    n_bits: int = 2048,
    fingerprint_chirality: bool = False,
    scaffold_chirality: bool = False,
) -> tuple[MoleculeGraph | None, str | None]:
    """Return a graph plus fingerprint, or ``(None, reason)`` when RDKit rejects the row."""

    if not isinstance(smiles, str) or not smiles.strip() or smiles.strip().lower() == "nan":
        return None, "empty_smiles"
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, "unparsable"
    try:
        scaffold = murcko_scaffold_from_mol(mol, include_chirality=scaffold_chirality)
    except Exception:
        return None, "scaffold_failed"
    atoms = [featurize_atom(atom) for atom in mol.GetAtoms()]
    if not atoms:
        return None, "no_atoms"
    sources: list[int] = []
    destinations: list[int] = []
    bond_features: list[list[float]] = []
    for bond in mol.GetBonds():
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        features = featurize_bond(bond)
        # Store each undirected bond as two directed message-passing edges.
        sources.extend((begin, end))
        destinations.extend((end, begin))
        bond_features.append(features)
        bond_features.append(features)
    if bond_features:
        edge_index = np.asarray([sources, destinations], dtype=np.int64)
        edge_attr = np.asarray(bond_features, dtype=np.float32)
    else:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_attr = np.zeros((0, BOND_FEATURE_DIM), dtype=np.float32)
    graph = MoleculeGraph(
        x=np.asarray(atoms, dtype=np.float32),
        edge_index=edge_index,
        edge_attr=edge_attr,
        fingerprint=morgan_fingerprint(
            mol,
            radius=radius,
            n_bits=n_bits,
            use_chirality=fingerprint_chirality,
        ),
        scaffold=scaffold,
        n_atoms=len(atoms),
    )
    return graph, None


def describe_features() -> str:
    lines = ["Atom features"]
    for name, dim in ATOM_SPEC:
        lines.append(f"  {name}: {dim}")
    lines.append(f"  total: {ATOM_FEATURE_DIM}")
    lines.append("Bond features")
    for name, dim in BOND_SPEC:
        lines.append(f"  {name}: {dim}")
    lines.append(f"  total: {BOND_FEATURE_DIM}")
    lines.append("Fingerprint: Morgan/ECFP, radius and bit length come from the run config")
    lines.append("Default fingerprint: radius 2, 2048 bits, chirality off")
    lines.append("Hydrogens are features on heavy atoms, not separate nodes")
    lines.append("Each bond is stored in both directions; there are no self-loops")
    return "\n".join(lines)


def main() -> None:
    print(describe_features())


if __name__ == "__main__":
    main()
