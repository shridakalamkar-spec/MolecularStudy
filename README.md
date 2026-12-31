# AMFLM

Reference implementation of the Adaptive Multimodal Molecular Features Language Model for molecular property prediction.

AMFLM encodes three views of a molecule, projects them into one width, and predicts a property:

1. A SMILES transformer produces token states and a pooled semantic vector.
2. A bond-aware message-passing network produces atom states and a pooled structural vector.
3. A Morgan fingerprint passes through a two-layer MLP.
4. A softmax gate weights the three pooled vectors.
5. Multi-head attention lets SMILES tokens read the atom states.
6. The sum of the gated vector and the attention vector goes through an MLP head.

The architecture follows the manuscript equations for gating, fusion, and the prediction head, with the sequence form of cross-modal attention spelled out below. Training, ablation, and baseline runs share one Bemis–Murcko scaffold split.

Tables 4 and 5 in the manuscript are the point estimates already reported there. This repository does not store those runs. A command below trains a new model and writes `mean ± sample standard deviation` from the runs you launch.

## Install

From the repository root, with Python 3.10 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Check the atom and bond feature layout:

```bash
python -m amflm.features
```

Run the tests and a short built-in demo (RDKit logP on 32 molecules, tiny encoder, no download):

```bash
pytest
python -m amflm.train --demo --epochs 3
```

`--demo` always uses the tiny SMILES encoder. It is a pipeline check, not a MoleculeNet result.

## Train

Reference settings live in `configs/amflm.yaml` (ChemBERTa-77M-MLM, 3-layer MPNN, fusion width 256, AdamW, batch 32, at most 100 epochs, patience 10). The first ChemBERTa run downloads the checkpoint and tokenizer from Hugging Face. MoleculeNet tables download from the DeepChem dataset bucket.

```bash
python -m amflm.train --config configs/amflm.yaml --dataset esol --seed 42
```

Datasets: `esol`, `freesolv`, `bbbp`, `clintox`.

One-epoch check with the from-scratch encoder, after the ESOL table has downloaded:

```bash
python -m amflm.train --config configs/smoke.yaml
```

Build the model and write the resolved config, split, and environment without training:

```bash
python -m amflm.train --config configs/amflm.yaml --dataset esol --dry-run
```

### Ablations

The ablation name overwrites the modality flags. `w/o Adaptive Fusion` keeps all three modalities and replaces the gate with equal weights (`1/3` each), so the prediction head still receives the fusion width. Concatenation would change that width and confound the comparison.

| Command | Manuscript row |
| --- | --- |
| `--ablation full` | Full AMFLM |
| `--ablation no_adaptive_fusion` | w/o Adaptive Fusion |
| `--ablation no_cross_attention` | w/o Cross-Modal Attention |
| `--ablation smiles_only` | SMILES Only |
| `--ablation graph_only` | Graph Only |

```bash
python -m amflm.train --config configs/amflm.yaml --dataset esol \
  --ablation no_adaptive_fusion --seed 42
```

### Several seeds

The manuscript's suggested seeds are 13, 21, 42, 87, and 100. The scaffold split does not depend on the seed. Each seed repeats initialization and optimization on that fixed split.

```bash
python -m amflm.experiments --config configs/amflm.yaml \
  --datasets esol freesolv bbbp clintox \
  --ablations full no_adaptive_fusion no_cross_attention smiles_only graph_only \
  --seeds 13 21 42 87 100
```

Aggregate finished runs:

```bash
python -m amflm.aggregate runs --out runs/summary.csv
```

`std` is the sample standard deviation (`ddof=1`) when a group has at least two finite scores.

### Matched fingerprint baseline

Morgan fingerprint (same radius and bit length as the neural run, unscaled) and a random forest of 500 trees, `max_features="sqrt"`, on the same scaffold indices:

```bash
python -m amflm.baselines --config configs/amflm.yaml --dataset esol --seed 42
```

`smiles_only` and `graph_only` are the SMILES-encoder and MPNN baselines. This repository does not reimplement MolBERT, MoLFormer, MV-GNN, Graphormer, or MolPROP, and it does not treat published numbers from those papers as matched results.

Reload a checkpoint and score its saved test indices:

```bash
python -m amflm.evaluate runs/esol/full/seed_42/checkpoint.pt
```

## Run directory

`runs/<dataset>/<ablation>/seed_<seed>/` contains:

| File | Contents |
| --- | --- |
| `resolved_config.yaml` | Settings after ablation flags are applied |
| `environment.json` | Python, package versions, GPU list, git commit |
| `split.json` | Scaffold indices and RDKit version |
| `metrics.json` | Test metric, per-task scores, best epoch |
| `history.json` | Train loss and validation score by epoch |
| `checkpoint.pt` | Best validation checkpoint, scaler, tokenizer, indices |
| `test_predictions.csv` | Source SMILES, labels, predictions |
| `test_modality_weights.csv` | Per-molecule gate weights |
| `dropped_smiles.txt` | Rows RDKit could not featurize, when any were dropped |

The test split is scored once, from the checkpoint with the best validation score. Regression monitors validation RMSE (lower is better). Classification monitors validation macro ROC-AUC (higher is better).

## Specification

This is the configuration the code trains. It is the reference setting from manuscript Section 4 and Table 3, written out so the remaining author-completion fields can be filled from one place.

**Tasks and files.** ESOL, FreeSolv, BBBP, and ClinTox are loaded from the DeepChem MoleculeNet CSV files.

| Dataset | Task | SMILES column | Target columns | Primary metric |
| --- | --- | --- | --- | --- |
| ESOL | regression | `smiles` | `measured log solubility in mols per litre` | RMSE |
| FreeSolv | regression | `smiles` | `expt` (experimental hydration free energy) | RMSE |
| BBBP | classification | `smiles` | `p_np` | ROC-AUC |
| ClinTox | classification | `smiles` | `FDA_APPROVED`, `CT_TOX` | mean ROC-AUC |

ClinTox is stored as `clintox.csv.gz` in the DeepChem bucket. The other three files are plain CSV. Counts from those files, after RDKit filtering, are:

| Dataset | Rows in file | Kept | Dropped | Train / valid / test |
| --- | --- | --- | --- | --- |
| ESOL | 1128 | 1128 | 0 | 902 / 113 / 113 |
| FreeSolv | 642 | 642 | 0 | 513 / 64 / 65 |
| BBBP | 2050 | 2039 | 11 unparsable | 1631 / 204 / 204 |
| ClinTox | 1484 | 1480 | 4 unparsable | 1184 / 148 / 148 |

ESOL, FreeSolv, and the 2039 parseable BBBP molecules match Table 2. The ClinTox file currently published by DeepChem has 1484 rows, and 1480 of them parse. That parsed set is what this code trains on. Table 2's count of 1478 is the older MoleculeNet figure.

ClinTox reports the unweighted mean of per-task ROC-AUC values. A task with only one class in a split is omitted from that mean. Per-task scores are stored in `metrics.json`. To score a single column, pass `--tasks CT_TOX`. Targets are not rescaled. Rows with an unparsable SMILES, a failed scaffold, or no observed label are dropped and listed in `dropped_smiles.txt`. The raw file is otherwise kept in source order, including duplicate SMILES.

**SMILES encoder.** `DeepChem/ChemBERTa-77M-MLM`. The tokenizer is the checkpoint tokenizer (byte-level BPE), loaded with `AutoTokenizer`. The body is the RoBERTa encoder from `AutoModel`, loaded with `add_pooling_layer=False`. The masked-language-model head is not loaded. The checkpoint config reports hidden size 384, 3 layers, 12 heads, and vocabulary size 600; the code reads the hidden size from that config at runtime rather than hardcoding it. The pooled vector is the projected `<s>` token at position 0. Sequences are truncated to 256 tokens and padded per batch. Weights are fine-tuned with the rest of the model unless `freeze_smiles_encoder` is set. An optional `smiles_lr` gives the encoder its own learning rate; the default is one shared rate. The `tiny` encoder is a separate from-scratch Transformer used by `--demo` and `configs/smoke.yaml`. Its vocabulary is fit on the training split only, unknown tokens are mapped to `<unk>`, and its pool is a masked mean. A dry run of the reference ESOL configuration reports 6,618,100 trainable parameters.

**Graph encoder.** Bond-aware MPNN, 3 layers, hidden size 256. Let `x_v` be the atom feature and `b_uv` the bond feature.

```text
h_v^0 = GELU(W_atom x_v + c_atom)
e_uv  = GELU(W_bond b_uv + c_bond)
m_v^{t+1} = sum_{u in N(v)} MLP([h_u^t ; h_v^t ; e_uv])
h_v^{t+1} = GRU(Dropout(m_v^{t+1}), h_v^t)
```

`MLP` is Linear → GELU → Linear. `N(v)` is the bonded neighborhood. Each undirected bond is stored as two directed edges. There are no self-loops. Hydrogens are not nodes; total hydrogen count is an atom feature. RDKit sanitizes the SMILES and supplies the atom order.

A shared linear layer maps node states into the fusion width, LayerNorm is applied to each projected node, and the graph vector is the mean of those projected nodes. The same projected nodes are the cross-attention keys and values.

**Atom features** (width 50), in order, each categorical block ending in an explicit other bin:

| Feature | Width | Bins |
| --- | --- | --- |
| atomic number | 11 | H, C, N, O, F, P, S, Cl, Br, I, other |
| degree | 7 | 0–5, other |
| formal charge | 6 | −2…2, other |
| total hydrogens | 6 | 0–4, other |
| explicit valence | 8 | 0–6, other |
| hybridization | 6 | SP, SP2, SP3, SP3D, SP3D2, other |
| aromatic | 1 | 0/1 |
| in ring | 1 | 0/1 |
| chirality | 4 | unspecified, tetrahedral CW, tetrahedral CCW, other |

Degree is RDKit `GetDegree()` (heavy-atom degree). Hydrogen count is `GetTotalNumHs()`.

**Bond features** (width 14). The same vector is copied onto both directed edges. Stereochemistry is RDKit's `BondStereo` label.

| Feature | Width | Bins |
| --- | --- | --- |
| bond type | 5 | single, double, triple, aromatic, other |
| conjugated | 1 | 0/1 |
| in ring | 1 | 0/1 |
| stereo | 7 | none, any, Z, E, cis, trans, other |

**Descriptor encoder.** RDKit Morgan fingerprint, radius 2, 2048 bits, chirality off. `StandardScaler` mean and scale are fit on the training partition only; a zero-variance bit keeps scale 1. The encoder is Linear → GELU → Dropout → Linear → GELU with hidden size 256, then a linear map and LayerNorm into the fusion width. No separate RDKit 2D descriptor block is concatenated.

**Alignment.** Every modality vector that enters the gate is the output of `Linear + LayerNorm` at width 256. That is the definition of the projected vectors in Eqs. (5) and (6).

**Adaptive gate.** GELU is σ. For the active modalities in the order smiles, graph, descriptor:

```text
alpha = softmax(W2 GELU(W1 [h_s ; h_g ; h_d] + b1) + b2)
h_fusion = alpha_s h_s + alpha_g h_g + alpha_d h_d
```

A one-modality ablation skips the gate and uses that projected vector.

**Cross-modal attention.** Eq. (7) writes Q, K, and V as single vectors. For one query vector and one key vector, `Q K^T` is a scalar and softmax of a scalar is 1, so that expression collapses to a linear map of the graph vector. The module therefore uses the multi-head sequence form:

```text
Q_i = H_s W_Q^i          H_s: projected SMILES token states, shape [batch, length, 256]
K_i = H_g W_K^i          H_g: projected atom states, shape [batch, atoms, 256]
V_i = H_g W_V^i
head_i = softmax(Q_i K_i^T / sqrt(d_k), pad keys removed) V_i
H = Concat(head_i) W_O
h_cross = LayerNorm(masked mean of H over non-pad tokens)
```

There are 8 heads when the fusion width is 256 (`d_k = 32`). `Concat` and `W_O` are PyTorch `MultiheadAttention`. Queries come from SMILES tokens and keys/values come from atoms. Padding tokens and padding atoms are excluded. The descriptor vector does not enter this attention.

**Prediction head and objective.**

```text
h_final = h_fusion + h_cross
y = MLP(h_final)
```

`h_cross` is omitted when attention is ablated. The MLP is Linear → GELU → Dropout → Linear. Regression uses mean squared error and reports RMSE. Classification uses binary cross-entropy with logits, applies a sigmoid at evaluation, and reports ROC-AUC. Labeled entries with a mask of 0 are left out of the loss. Dropout on new modules is 0.1. ChemBERTa keeps the dropout stored in its checkpoint.

**Optimization.** AdamW, learning rate `1e-4`, weight decay `1e-5`, batch size 32, maximum 100 epochs. Early stopping uses the validation metric with patience 10. There is no learning-rate scheduler and no gradient clipping unless `grad_clip` is set. The best validation checkpoint is the one scored on the test split.

**Scaffold split.** Bemis–Murcko scaffolds from RDKit `MurckoScaffoldSmiles`, chirality off. Acyclic molecules share one empty-string scaffold, which is the DeepChem grouping. Groups are sorted by descending size, with ties broken by descending first index. With `N` molecules, `train_cutoff = 0.8 N` and `valid_cutoff = 0.9 N`, each whole group is assigned by:

```text
if len(train) + len(group) > train_cutoff:
    if len(train) + len(valid) + len(group) > valid_cutoff:
        assign group to test
    else:
        assign group to validation
else:
    assign group to train
```

Each group is considered on its own. After a large group misses the train cutoff, a later smaller group can still go to train when it fits. On a very small collection that can leave validation or test empty, and training then stops with an error instead of scoring an empty partition.

The training seed does not change these indices. `split.json` records the indices, the RDKit version, and a SHA-256 of the filtered SMILES list. Evaluation reloads those indices and refuses to score a checkpoint if the filtered list has changed.

**Environment record.** `environment.json` in each run directory stores the Python version, platform, installed package versions, CUDA/MPS availability, GPU names when a GPU is visible, and the git commit. That file is the source for the manuscript's computational-environment fields. CPU model and installed RAM are machine facts this process does not invent.

## Manuscript point estimates

Copied from the manuscript so a later matched rerun can sit next to them. They are not outputs of this repository.

| Model | ESOL RMSE | FreeSolv RMSE | BBBP ROC-AUC | ClinTox ROC-AUC |
| --- | --- | --- | --- | --- |
| ChemBERTa | 0.88 | 1.35 | 0.71 | 0.89 |
| MolBERT | 0.85 | 1.30 | 0.73 | 0.90 |
| MoLFormer | 0.82 | 1.28 | 0.74 | 0.91 |
| MV-GNN | 0.80 | 1.22 | 0.76 | 0.92 |
| Graphormer | 0.78 | 1.20 | 0.77 | 0.93 |
| MolPROP | 0.75 | 1.15 | 0.79 | 0.94 |
| AMFLM | 0.70 | 1.05 | 0.83 | 0.96 |

| Variant | ESOL RMSE | FreeSolv RMSE | BBBP ROC-AUC | ClinTox ROC-AUC |
| --- | --- | --- | --- | --- |
| Full AMFLM | 0.70 | 1.05 | 0.83 | 0.96 |
| w/o Adaptive Fusion | 0.76 | 1.15 | 0.79 | 0.93 |
| w/o Cross-Modal Attention | 0.74 | 1.12 | 0.80 | 0.94 |
| SMILES Only | 0.82 | 1.28 | 0.74 | 0.91 |
| Graph Only | 0.80 | 1.22 | 0.76 | 0.92 |

## Layout

```text
configs/amflm.yaml          reference training configuration
configs/smoke.yaml          one-epoch tiny-encoder check
src/amflm/features.py       atom, bond, and Morgan features
src/amflm/splits.py         Bemis–Murcko assignment
src/amflm/data.py           MoleculeNet download and batches
src/amflm/models/           MPNN, SMILES encoder, gate, attention, head
src/amflm/train.py          training and early stopping
src/amflm/evaluate.py       reload a checkpoint
src/amflm/baselines.py      Morgan + random forest
src/amflm/experiments.py    dataset × ablation × seed loop
src/amflm/aggregate.py      mean ± sample standard deviation
tests/                      feature, split, model, and demo-train tests
```

## Citation

Shrida Kalamkar and Balaji Magar, School of Engineering and Technology, DES Pune University. See `CITATION.cff`.

## Reviewer revision
See [REVIEWER_REVISION.md](REVIEWER_REVISION.md) for the new ten-seed runner,
fingerprint CPU controls, statistical validation and explicit execution limits.

Archived verified CPU results: [results/reviewer_cpu](results/reviewer_cpu/README.md).

### Verified Colab regression experiments (31 December 2026)

[Actual Colab results, archived predictions, statistics and fixed splits](results/colab_20261231/README.md): 140 completed fits (100 neural and 40 fingerprint controls) across ESOL and FreeSolv. The earlier CPU classification results are separate. Neural classification and external neural baseline experiments remain unexecuted. [Protocol-locked Colab notebook and exact source](experiments/colab/README.md).
