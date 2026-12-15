import numpy as np

from amflm.features import (
    ATOM_FEATURE_DIM,
    BOND_FEATURE_DIM,
    atom_feature_spec,
    bond_feature_spec,
    featurize_molecule,
)


def test_feature_spec_matches_vectors():
    assert sum(dim for _, dim in atom_feature_spec()) == ATOM_FEATURE_DIM
    assert sum(dim for _, dim in bond_feature_spec()) == BOND_FEATURE_DIM


def test_ethanol_graph_is_bidirected():
    graph, reason = featurize_molecule("CCO")
    assert reason is None and graph is not None
    assert graph.x.shape == (3, ATOM_FEATURE_DIM)
    assert graph.edge_index.shape[1] == 4
    assert graph.edge_attr.shape == (4, BOND_FEATURE_DIM)
    assert graph.fingerprint.shape == (2048,)
    assert graph.fingerprint.sum() > 0
    pairs = set(zip(graph.edge_index[0].tolist(), graph.edge_index[1].tolist()))
    assert pairs == {(0, 1), (1, 0), (1, 2), (2, 1)}


def test_benzene_has_twelve_directed_edges():
    graph, reason = featurize_molecule("c1ccccc1")
    assert reason is None and graph is not None
    assert graph.n_atoms == 6
    assert graph.edge_index.shape[1] == 12
    assert graph.scaffold == featurize_molecule("c1ccccc1O")[0].scaffold


def test_invalid_smiles_are_rejected():
    graph, reason = featurize_molecule("not_a_smiles")
    assert graph is None
    assert reason == "unparsable"


def test_fingerprint_width_follows_the_argument():
    graph, reason = featurize_molecule("CCO", n_bits=128, radius=2)
    assert reason is None and graph is not None
    assert graph.fingerprint.shape == (128,)
    assert graph.fingerprint.dtype == np.float32
