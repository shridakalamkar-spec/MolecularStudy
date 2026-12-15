import torch

from amflm.config import apply_ablation, load_config
from amflm.data import Collator, DEMO_SMILES, MoleculeDataset, demo_table, prepare_data
from amflm.metrics import task_loss
from amflm.models.amflm import build_model
from amflm.models.fusion import AdaptiveGate, CrossModalAttention
from amflm.models.smiles import SmilesFeaturizer
from amflm.features import ATOM_FEATURE_DIM, BOND_FEATURE_DIM
import torch.nn.functional as F


def _tiny_config(**updates):
    cfg = load_config(None)
    cfg.dataset = "demo"
    cfg.device = "cpu"
    cfg.model.smiles_encoder = "tiny"
    cfg.model.fusion_dim = 32
    cfg.model.gnn_hidden = 32
    cfg.model.gnn_layers = 2
    cfg.model.descriptor_hidden = 32
    cfg.model.tiny_hidden = 32
    cfg.model.tiny_layers = 1
    cfg.model.tiny_heads = 4
    cfg.model.cross_attention_heads = 4
    cfg.model.dropout = 0.0
    cfg.model.max_smiles_length = 64
    for key, value in updates.items():
        setattr(cfg, key, value)
    return cfg


def _batch(cfg, n=4):
    prepared = prepare_data(cfg, demo_table())
    featurizer = SmilesFeaturizer(cfg.model)
    featurizer.fit([prepared.records[i].smiles for i in prepared.split["train"]])
    dataset = MoleculeDataset(prepared.records, prepared.split["train"][:n], prepared.scaler)
    samples = [dataset[i] for i in range(len(dataset))]
    return Collator(featurizer, cfg.model)(samples), featurizer, prepared


def _model(cfg, featurizer, n_tasks=1):
    apply_ablation(cfg)
    return build_model(
        cfg,
        n_tasks=n_tasks,
        vocab_size=featurizer.vocab_size,
        atom_dim=ATOM_FEATURE_DIM,
        bond_dim=BOND_FEATURE_DIM,
    )


def test_gate_matches_the_manuscript_equation():
    torch.manual_seed(0)
    gate = AdaptiveGate(dim=4, n_modalities=3, hidden=5)
    modalities = [torch.randn(2, 4), torch.randn(2, 4), torch.randn(2, 4)]
    alpha = gate(modalities)
    logits = gate.fc2(F.gelu(gate.fc1(torch.cat(modalities, dim=-1))))
    expected = torch.softmax(logits, dim=-1)
    assert torch.allclose(alpha, expected)
    assert torch.allclose(alpha.sum(dim=-1), torch.ones(2))


def test_cross_attention_ignores_padded_positions():
    torch.manual_seed(0)
    attention = CrossModalAttention(dim=32, n_heads=4, dropout=0.0)
    attention.eval()
    query = torch.randn(2, 5, 32)
    key = torch.randn(2, 4, 32)
    query_pad = torch.zeros(2, 5, dtype=torch.bool)
    key_pad = torch.zeros(2, 4, dtype=torch.bool)
    query_pad[:, -1] = True
    key_pad[:, -1] = True
    original = attention(query, query_pad, key, key_pad)
    query2 = query.clone()
    key2 = key.clone()
    query2[:, -1] = torch.randn(2, 32)
    key2[:, -1] = torch.randn(2, 32)
    changed = attention(query2, query_pad, key2, key_pad)
    assert torch.allclose(original, changed, atol=1e-5)


def test_full_forward_and_uniform_ablation():
    cfg = _tiny_config()
    batch, featurizer, _ = _batch(cfg)
    model = _model(cfg, featurizer)
    model.eval()
    logits, alpha = model(batch)
    assert logits.shape == (4, 1)
    assert alpha.shape == (4, 3)
    assert torch.allclose(alpha.sum(dim=-1), torch.ones(4), atol=1e-5)

    static = _tiny_config(ablation="no_adaptive_fusion")
    static_batch, static_featurizer, _ = _batch(static)
    static_model = _model(static, static_featurizer)
    static_model.eval()
    _, static_alpha = static_model(static_batch)
    assert torch.allclose(static_alpha, torch.full_like(static_alpha, 1.0 / 3.0))


def test_single_modality_ablations_change_the_active_set():
    for ablation, names in (("smiles_only", ["smiles"]), ("graph_only", ["graph"])):
        cfg = _tiny_config(ablation=ablation)
        batch, featurizer, _ = _batch(cfg)
        model = _model(cfg, featurizer)
        model.eval()
        logits, alpha = model(batch)
        assert model.modality_names == names
        assert logits.shape == (4, 1)
        assert alpha.shape == (4, 1)
        assert torch.allclose(alpha, torch.ones_like(alpha))


def test_backward_reaches_every_modality():
    cfg = _tiny_config()
    batch, featurizer, prepared = _batch(cfg)
    model = _model(cfg, featurizer, n_tasks=len(prepared.task_names))
    model.train()
    logits, _ = model(batch)
    loss = task_loss(logits, batch["y"], batch["y_mask"], prepared.task_type)
    loss.backward()
    watched = [
        model.proj_smiles.linear.weight,
        model.proj_graph.linear.weight,
        model.proj_descriptor.linear.weight,
        model.gate.fc2.weight,
        model.cross_attention.attention.in_proj_weight,
        model.head[-1].weight,
    ]
    assert all(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in watched)


def test_demo_smiles_are_the_built_in_set():
    assert len(DEMO_SMILES) >= 24
    assert len(set(DEMO_SMILES)) == len(DEMO_SMILES)
