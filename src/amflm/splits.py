"""Bemis–Murcko scaffold split, following DeepChem's ScaffoldSplitter.

Assignment rule (DeepChem ``ScaffoldSplitter.split``):

* Group molecules by Bemis–Murcko scaffold. Molecules with an empty scaffold
  (no rings) share one group. This is the DeepChem empty-scaffold policy.
* Sort groups by descending size, breaking ties by descending first index.
* Let ``train_cutoff = 0.8 N`` and ``valid_cutoff = 0.9 N``.
* Place a whole group into train while ``len(train) + len(group) <= train_cutoff``.
* Otherwise place it into validation while
  ``len(train) + len(valid) + len(group) <= valid_cutoff``.
* Otherwise place the whole group into test.

A later group is considered independently. If a large group misses the train
cutoff, a following smaller group can still land in train when it fits.
That can leave validation or test empty on a tiny collection of scaffolds;
training rejects an empty partition.

The training seed does not enter this function. Every AMFLM seed and every
baseline reuses the indices produced here. The inequalities are strict
``>`` comparisons, matching DeepChem, so a group that lands exactly on a
cutoff stays in the earlier partition.
"""

from __future__ import annotations

from typing import Sequence

from amflm.features import murcko_scaffold_from_mol
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def murcko_scaffold(smiles: str, include_chirality: bool = False) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Cannot parse SMILES for scaffold generation: {smiles}")
    return murcko_scaffold_from_mol(mol, include_chirality=include_chirality)


def assign_groups(
    groups: Sequence[Sequence[int]],
    *,
    n: int,
    frac_train: float = 0.8,
    frac_valid: float = 0.1,
    frac_test: float = 0.1,
) -> dict[str, list[int]]:
    fraction_sum = frac_train + frac_valid + frac_test
    if abs(fraction_sum - 1.0) > 1e-6:
        raise ValueError("Split fractions must sum to 1")
    train_cutoff = frac_train * n
    valid_cutoff = (frac_train + frac_valid) * n
    train: list[int] = []
    valid: list[int] = []
    test: list[int] = []
    for group in groups:
        group_list = list(group)
        if len(train) + len(group_list) > train_cutoff:
            if len(train) + len(valid) + len(group_list) > valid_cutoff:
                test.extend(group_list)
            else:
                valid.extend(group_list)
        else:
            train.extend(group_list)
    return {"train": train, "valid": valid, "test": test}


def bemis_murcko_split(
    smiles: Sequence[str],
    scaffolds: Sequence[str] | None = None,
    *,
    frac_train: float = 0.8,
    frac_valid: float = 0.1,
    frac_test: float = 0.1,
    include_chirality: bool = False,
) -> dict[str, list[int] | int | list[int]]:
    if scaffolds is None:
        scaffold_list = [murcko_scaffold(smi, include_chirality) for smi in smiles]
    else:
        scaffold_list = list(scaffolds)
        if len(scaffold_list) != len(smiles):
            raise ValueError("scaffolds and smiles must have the same length")
    grouped: dict[str, list[int]] = {}
    for index, scaffold in enumerate(scaffold_list):
        grouped.setdefault(scaffold, []).append(index)
    for indices in grouped.values():
        indices.sort()
    groups = [
        indices
        for _, indices in sorted(
            grouped.items(),
            key=lambda item: (len(item[1]), item[1][0]),
            reverse=True,
        )
    ]
    assigned = assign_groups(
        groups,
        n=len(smiles),
        frac_train=frac_train,
        frac_valid=frac_valid,
        frac_test=frac_test,
    )
    assigned["n_scaffolds"] = len(groups)
    assigned["scaffold_sizes"] = [len(group) for group in groups]
    return assigned


def require_nonempty(split: dict) -> None:
    empty = [name for name in ("train", "valid", "test") if len(split[name]) == 0]
    if empty:
        raise RuntimeError(
            "Scaffold split left "
            + ", ".join(empty)
            + " empty. DeepChem's greedy assignment never breaks a scaffold "
            "group apart, so a handful of large scaffolds can miss a partition. "
            "Use a larger and more diverse set of molecules."
        )
