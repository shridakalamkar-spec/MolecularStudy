from amflm.data import DEMO_SMILES
from amflm.splits import assign_groups, bemis_murcko_split, murcko_scaffold, require_nonempty


def test_singleton_cutoffs_match_the_deepchem_inequalities():
    smiles = [f"m{i}" for i in range(10)]
    scaffolds = [f"s{i}" for i in range(10)]
    split = bemis_murcko_split(smiles, scaffolds=scaffolds)
    assert split["train"] == [9, 8, 7, 6, 5, 4, 3, 2]
    assert split["valid"] == [1]
    assert split["test"] == [0]


def test_later_small_group_can_still_fit_in_train():
    # Train cutoff is 8. The size-2 group does not fit in the remaining train
    # slot, so it goes to validation. The following size-1 group does fit
    # (7 + 1 is not greater than 8), so it returns to train and test stays empty.
    groups = [[0, 1, 2, 3, 4, 5, 6], [7, 8], [9]]
    split = assign_groups(groups, n=10)
    assert split["train"] == [0, 1, 2, 3, 4, 5, 6, 9]
    assert split["valid"] == [7, 8]
    assert split["test"] == []
    try:
        require_nonempty(split)
    except RuntimeError as exc:
        assert "test" in str(exc)
    else:
        raise AssertionError("an empty test partition should be rejected")


def test_partitions_are_disjoint_and_complete():
    smiles = [f"m{i}" for i in range(12)]
    scaffolds = [f"s{i % 4}" for i in range(12)]
    split = bemis_murcko_split(smiles, scaffolds=scaffolds)
    combined = split["train"] + split["valid"] + split["test"]
    assert sorted(combined) == list(range(12))
    assert len(combined) == len(set(combined))
    homes: dict[str, set[str]] = {}
    for name in ("train", "valid", "test"):
        for index in split[name]:
            homes.setdefault(scaffolds[index], set()).add(name)
    assert all(len(parts) == 1 for parts in homes.values())


def test_phenol_shares_benzene_scaffold_and_acyclics_share_empty():
    benzene = murcko_scaffold("c1ccccc1")
    assert benzene == murcko_scaffold("c1ccccc1O")
    assert benzene != murcko_scaffold("C1CCCCC1")
    assert murcko_scaffold("CCO") == ""
    assert murcko_scaffold("CCC") == ""
    split = bemis_murcko_split(["CCO", "CCC", "c1ccccc1"])
    def part(index: int) -> str:
        for name in ("train", "valid", "test"):
            if index in split[name]:
                return name
        raise AssertionError(index)
    assert part(0) == part(1)


def test_demo_molecules_fill_every_partition():
    split = bemis_murcko_split(list(DEMO_SMILES))
    require_nonempty(split)
    assert sum(len(split[name]) for name in ("train", "valid", "test")) == len(DEMO_SMILES)
