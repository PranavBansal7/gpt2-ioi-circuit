# GPT-2 Small IOI Circuit: Reverse-Engineering Indirect Object Identification via Causal Tracing and Path Patching

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![TransformerLens](https://img.shields.io/badge/TransformerLens-1.14+-green.svg)](https://github.com/TransformerLensOrg/TransformerLens)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This project reproduces and extends the **26-head, seven-class Indirect Object Identification (IOI) circuit** in **GPT-2 Small** described by [Wang et al. (2022)](https://arxiv.org/abs/2211.00593).

- **Circuit reproduction (scripts 01–12).** Trace how attention heads detect repeated names, suppress the subject, and promote the indirect object. The analyses use direct logit attribution, activation and path patching, output-value (OV) copying scores, and template-conditional mean ablation.
- **Held-out sparse autoencoder (SAE) experiment (script 13).** Rank features from a pretrained layer-9 SAE on development prompts, then patch a small subset on prompts with disjoint names and template families. Measure changes in the model's logit gap and in a Name Mover head's attention.

## Held-out SAE feature patching

The experiment freezes a gradient-based feature ranking on **156 development pairs** and patches feature differences at the final prompt token, just before layer 9. It evaluates both orientations of **156 held-out pairs** (312 prompts) with fixed clean answer labels.

| Intervention | Held-out logit-gap recovery |
| --- | ---: |
| Top 16 SAE features | **26.1%** (95% CI 24.4–27.6%) |
| 16 frequency-matched random features (mean of 10 draws) | **0.52%** |
| All SAE features | **32.0%** |
| Full residual patch | **91.5%** |

The top-16 patch shifted **L9H9** attention toward the indirect object relative to the repeated subject by **32.6 percentage points** (95% CI 28.9–36.2). It flipped the two-name preference on **47 of 312** prompts. The patched mean logit gap was **−1.552**, so the model still favored the subject on average. Establishing L9H9 mediation would require a separate intervention on that head.

See the [experiment protocol and rerun instructions](results/sae_feature_patching.md) and the [saved results](results/sae_feature_patching.json).

![Held-out IOI logit-gap recovery and L9H9 attention shift by number of patched features](results/sae_feature_patching.png)

---

## Circuit Architecture & Information Flow

The IOI task requires a language model to complete prompts such as:

> **"When John and Mary went to the shops, John gave the bag to"** &rarr; **" Mary"**

Resolving this reference requires a multi-stage distributed circuit spanning 26 attention heads across 7 functional classes:

```mermaid
flowchart TD
    subgraph InputTokens["Input Prompt Sequence"]
        T_S1["pos(S1): ' John'"]
        T_IO["pos(IO): ' Mary'"]
        T_S2["pos(S2): ' John'"]
        T_END["pos(END): ' to'"]
    end

    subgraph EarlyHeads["1. Duplicate & Previous Token Detection (Layers 0-4)"]
        direction TB
        Dup["Duplicate Token Heads (L0H1, L0H10, L3H0)\nAttend from pos(S2) -> pos(S1)\nSignal: 'John is duplicated'"]
        Prev["Previous Token Heads (L2H2, L4H11)\nAttend to pos(i - 1)\nMove S1 identity to pos(S1+1)"]
    end

    subgraph InductionHeads["2. Induction Heads (Layers 5-7)"]
        Ind["Induction Heads (L5H5, L5H8, L5H9, L6H9, L7H2, L7H10)\nAttend from pos(S2) to pos(S1+1)\nConfirm duplicate sequence context"]
    end

    subgraph SInhibition["3. S-Inhibition Heads (Layers 7-8)"]
        SInh["S-Inhibition Heads (L7H3, L7H9, L8H6, L8H10)\nLocation: pos(END)\nRead Value signals from Duplicate & Induction heads\nSuppress attention/representation of duplicate subject 'John'"]
    end

    subgraph NameMovers["4. Name Mover Heads (Layers 9-10)"]
        NM["Name Mover Heads (L9H6, L9H9, L10H0)\nLocation: pos(END)\nSince 'John' is suppressed, attend strongly to 'Mary' (IO)\nDirectly write +W_U['Mary'] into final residual stream"]
    end

    subgraph BackupAndNegative["5. Backup & Anti-Copying Regulation (Layers 10-11)"]
        BNM["Backup Name Movers (L10H1, L10H2, L10H6, L10H10, L11H2, L11H9)\nCompensate if primary Name Movers are ablated"]
        NNM["Negative Name Movers (L10H7, L11H10)\nApply a negative write in the IO direction\nReduces the IO logit"]
    end

    subgraph Output["Output Prediction"]
        Logits["Vocabulary Logits:\nlogit(' Mary') - logit(' John') = +3.5519"]
    end

    T_S2 --> Dup
    T_S1 --> Dup
    T_S1 --> Prev
    Prev --> Ind
    T_S2 --> Ind
    Dup & Ind -->|Value inputs| SInh
    SInh -->|Inhibition signal| NM
    T_IO --> NM
    NM -->|Direct logit write| Logits
    NM -.->|Ablation trigger| BNM
    BNM -.->|Backup logit write| Logits
    NM & T_IO --> NNM
    NNM -->|Suppression write| Logits
```

---

## Empirical Benchmark Results & Quantitative Metrics

This table summarizes the circuit reproduction. See the [historical metrics](results/ioi_circuit_metrics.json), the [unified benchmark summary](results/benchmark_summary.json), and the [notes on why the saved retention figures differ](results/benchmark_notes.md).

| Mechanistic Property | Target Component / Circuit Node | Empirical Metric | Baseline / Comparison | Significance |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline Preference** | Full GPT-2 Small | **+3.5519 logit diff** | -3.5519 on corrupted input | Positive mean preference for the indirect object on the baseline prompts |
| **Direct Logit Attribution (DLA)** | Primary Name Mover **L9H9** | **+2.9855 Δlogit** | Next head: L9H6 (+1.3845) | Accounts for **84.1%** of total model logit preference alone |
| **DLA Suppression** | Negative Name Mover **L10H7** | **-1.8987 Δlogit** | Negative head: L11H10 (-0.9702) | Dedicated anti-copying head actively suppressing IO logit |
| **Residual Stream Tracing** | Layers 0–8 at **pos(S2)** | **65.7–100.1% recovery** at reported layers | Clean-to-corrupted activation patch | Early residual patches at the repeated subject recover much of the logit gap |
| **Residual Stream Tracing** | Layers 9–11 at **pos(END)** | **93.8–100.5% recovery** | Clean-to-corrupted activation patch | Late residual patches at the final prompt token recover much of the gap |
| **Head Activation Patching** | S-Inhibition **L8H6** / **L8H10** | **31.9% (L8H6), 27.8% (L8H10) recovery** | Clean-to-corrupted head-output patch | Each head partially recovers the clean logit gap |
| **Component Decomposition** | S-Inhibition **L8H6** (value input) | **31.7% recovery** | Pattern: 1.0% | Value patching recovers nearly as much as patching the full head output |
| **Component Decomposition** | Induction head **L5H5** (attention pattern) | **34.4% recovery** | Query: 34.4%, value: −0.03% | The pattern and query patches recover much more of the gap than the value patch |
| **Direct Path Patching** | Head → Final Residual (`resid_post`) | **L9H9: -0.9217 metric drop** | Corrupted baseline: -1.000 | Corrupting this path removes **92.2%** of the clean–corrupted logit gap |
| **Inhibitory Path Patching** | Negative Name Mover **L10H7** | **+0.5408 metric gain** | Clean baseline: 0.000 | Corrupting this path raises the logit gap by **54.1%** of the clean–corrupted span |
| **Sender Path Patching** | Earlier heads → S-Inhibition V inputs | **L5H5: -0.3395, L6H9: -0.1289** | Early: L3H0 (-0.1186) | Sender patches through S-Inhibition value inputs reduce the logit gap |
| **Writing-Direction Alignment** | Name Mover **L9H9** at pos(END) | **+66.33 projection, r = +0.6387** | Attention mean: 0.8170 | Attention to IO correlates with positive unembedding projection |
| **Anti-Writing Alignment** | Negative Name Mover **L11H10** | **-33.85 projection, r = -0.6517** | Attention mean: 0.6425 | Attention to IO correlates with inverted negative unembedding write |
| **OV Copying Score (+W_OV)** | Name Movers **L9H9**, **L9H6**, **L10H0** | **100.0%, 94.5%, 94.5%** top-5 copying | 109 single-token names | Isolated OV maps promote the input name |
| **OV Anti-Copying (−W_OV)** | Negative Name Movers **L10H7**, **L11H10** | **100.0%** top-5 copying after sign reversal | 109 single-token names | Their isolated OV maps have the opposite sign to copying |
| **Early Head Attention Scans** | Previous-Token Head **L4H11** | **98.92% attention on pos(i-1)** | Duplicate Head: L3H0 (63.01%) | Confirms specialized diagonal routing mechanisms on random sequences |
| **Minimal Circuit Faithfulness** | **26-Head Proposed Circuit** | **37.91% retention in the unified benchmark** | 85.1% in the historical metrics | [Configuration and provenance](results/benchmark_notes.md) |
| **Conditional Minimality** | Negative Movers: **L10H7** / **L11H10** | **42.37% (L10H7), 36.92% (L11H10)** | Group mean: **39.65%** | Highest minimality scores across all 7 circuit categories |

---

## Theoretical Formulations

### 1. Task Logit Difference Metric
Let $x \in \mathcal{V}^N$ denote a sequence of token IDs of context length $N$. Let $y_{\text{IO}}, y_{\text{S}} \in \mathcal{V}$ denote the correct indirect object token and the incorrect repeated subject token respectively. The model logit difference at sequence termination $N$ is:

$$
\mathcal{M}_{\text{IOI}}(x) = \ell(x)_N[y_{\text{IO}}] - \ell(x)_N[y_{\text{S}}]
$$

where the unembedded logit vector from final residual stream $r_N \in \mathbb{R}^{d_{\text{model}}}$ is:

$$
\ell(x)_N = W_U \cdot \text{LN}_{\text{final}}(r_N)
$$

### 2. Direct Logit Attribution (DLA)
The final residual stream is the additive sum of initial embeddings and all attention and MLP outputs across layers $l \in [0, L-1]$:

$$
r_N = r_0 + \sum_{l=0}^{L-1} \left( \sum_{h=0}^{H-1} z_N^{l,h} \, W_O^{l,h} + \text{MLP}^l(r_N^l) \right)
$$

Defining the prompt-specific unembedding difference direction:

$$
d_{\text{diff}} = W_U[:, y_{\text{IO}}] - W_U[:, y_{\text{S}}] \in \mathbb{R}^{d_{\text{model}}}
$$

Each individual head $(l, h)$'s direct linear attribution to the IO-vs-S margin is:

$$
\text{DLA}(l, h) = \left( \text{LN-scale}_N \odot \left( z_N^{l,h} \, W_O^{l,h} \right) \right)^T d_{\text{diff}}
$$

The [attribution script](02_direct_logit_attribution.py) verifies that projecting the final residual reconstructs the mean model logit gap (+3.551880 to six decimal places).

### 3. Normalized Causal Activation Patching
To measure the effect of restoring activation $a^{l,h}$ at position $p$, we run corrupted inputs $x_{\text{corrupt}}$ (where subject names are swapped) while substituting clean activations $a_{\text{clean}}^{l,h}[p]$ via hook intervention:

$$
\text{Recovery}(a^{l,h}[p]) = \frac{\mathcal{M}_{\text{IOI}}(x_{\text{corrupt}} \mid a^{l,h}[p] \leftarrow a_{\text{clean}}^{l,h}[p]) - \mathcal{M}_{\text{IOI}}(x_{\text{corrupt}})}{\mathcal{M}_{\text{IOI}}(x_{\text{clean}}) - \mathcal{M}_{\text{IOI}}(x_{\text{corrupt}})}
$$

Where 0.0 indicates corrupted-level performance and 1.0 indicates complete recovery of clean model capability.

### 4. Causal Path Patching
Path patching measures information transferred along a specific edge $u \to v$ in the computational graph.
To evaluate the edge from sender head $h_s$ to the final residual stream, all downstream attention heads are frozen to their clean cache activations $z_{\text{clean}}$, while sender $h_s$ is patched from the corrupted cache:

$$
\text{Effect}(h_s \to \text{resid}_{\text{post}}) = \frac{\mathcal{M}_{\text{IOI}}(x_{\text{clean}} \mid z^{l_s, h_s} \leftarrow z_{\text{corrupt}}^{l_s, h_s}, \, z^{\text{downstream}} \leftarrow z_{\text{clean}}^{\text{downstream}}) - \mathcal{M}_{\text{IOI}}(x_{\text{clean}})}{\mathcal{M}_{\text{IOI}}(x_{\text{clean}}) - \mathcal{M}_{\text{IOI}}(x_{\text{corrupt}})}
$$

This cleanly separates heads that write directly to the logits (e.g. L9H9: -0.9217) from intermediate routing heads that only affect downstream attention patterns.

### 5. Output-Value (OV) Copying
For a candidate name-mover head, the isolated transformation mapping an input token representation through the OV circuit to the output logits is:

$$
T_{\text{OV}}^{l,h} = W_U \cdot \text{LN}_{\text{final}} \left( (W_E + \text{MLP}_0) \cdot W_V^{l,h} \, W_O^{l,h} \right)
$$

Evaluating whether the input token is predicted among the top-5 ($k=5$) logits under $+W_{\text{OV}}$ verifies positive name movers (L9H9: 100%, L9H6: 94.5%). Testing under $-W_{\text{OV}}$ exposes negative name movers (L10H7: 100%, L11H10: 100%) that mathematically compute anti-copying.

### 6. Template-Conditional Mean Ablation & Minimality Scoring
Let $\mathcal{C}$ denote the 26-head circuit candidate and $\mathcal{K} \subset \mathcal{C}$ denote a subset of related parallel heads. All heads $(l, h) \notin \mathcal{C}$ are ablated by substituting their output with the empirical mean activation computed over an uncorrelated ABC reference dataset grouped by prompt template:

$$
\mu_{\text{ABC}}^l[t, p] = \frac{1}{|D_t|} \sum_{x \in D_t} z^l[x, p]
$$

The conditional minimality score $M(v)$ for head $v \in \mathcal{C}$ measures its marginal performance contribution once reference set $\mathcal{K}$ is already removed:

$$
M(v) = \frac{\left| \mathcal{M}_{\text{IOI}}(\mathcal{C} \setminus \mathcal{K}) - \mathcal{M}_{\text{IOI}}(\mathcal{C} \setminus (\mathcal{K} \cup \{v\})) \right|}{\left| \mathcal{M}_{\text{IOI}}(\text{Full Model}) \right|}
$$

The score measures a head's marginal contribution under the specified ablation. For example, the historical score for backup head L10H10 was 21.24% under its reference ablation.

---

## Repository Structure

```
├── 01_ioi_logit_difference.py           # Task setup, template construction & logit-difference baseline
├── 02_direct_logit_attribution.py       # Per-head projection onto unembedding difference direction
├── 03_residual_activation_patching.py   # Spatiotemporal residual-stream sweep (pos S2 -> pos END transition)
├── 04_head_activation_patching.py       # Full 144-head z-activation causal recovery scan
├── 05_head_component_patching.py        # Decomposition into Q, K, V, Pattern, and Z activations
├── 06_path_patching_final_resid.py      # Direct causal path tracing from heads to final residual stream
├── 07_path_patching_s_inhibition.py     # Causal path tracing from sender heads into S-inhibition V-inputs
├── 08_name_mover_copying_evidence.py    # END->IO attention vs. writing-direction projection alignment
├── 09_ov_name_copying_scores.py         # Full 109-name vocabulary OV copying and anti-copying evaluation
├── 10_early_head_validation.py          # Functional classification of Duplicate, Previous, and Induction heads
├── 11_minimal_circuit_mean_ablation.py  # 26-head circuit validation via template-conditional mean ablation
├── 12_circuit_minimality_scores.py      # Conditional minimality scoring uncovering redundancy and backup heads
├── 13_sae_feature_patching.py          # Held-out patching of pretrained layer-9 SAE features
├── sae_ioi_{data,patching,report}.py     # Matched pairs, feature-transfer helpers, and reporting
├── legacy_ioi_data.py                   # Original eight-prompt sanity-check data
├── run_benchmarks.py                    # Unified CLI benchmark runner & metric tabulator
├── results/
│   ├── ioi_circuit_metrics.json         # Serialized empirical findings across all 12 modules
│   ├── benchmark_summary.json           # Metrics from the circuit benchmark runner
│   ├── benchmark_notes.md               # Circuit retention provenance
│   ├── sae_feature_patching.md          # SAE protocol, results, and rerun commands
│   └── sae_feature_patching.{json,png}  # SAE results and figure
├── tests/                               # Circuit and SAE helper tests
├── requirements.txt                     # Circuit and test dependencies
├── requirements-sae.txt                 # Additional SAE experiment dependencies
├── LICENSE                              # MIT License
└── README.md                            # Complete architectural documentation & empirical benchmarks
```

---

## Quickstart

### Circuit reproduction
Clone the repository and install the dependencies:
```bash
git clone https://github.com/PranavBansal7/gpt2-ioi-circuit.git
cd gpt2-ioi-circuit
python -m pip install -r requirements.txt
```

### Tests
Verify mathematical operations, metric calibrations, hook isolation, and tensor shapes:
```bash
python -m pytest tests/ -v
```

### Circuit benchmark runner

Run the baseline and direct attribution, component patching, writing-direction projections, and circuit-ablation benchmarks. The runner writes the results to `results/benchmark_summary.json`.
```bash
python run_benchmarks.py --save
```

### SAE experiment

```bash
python -m pip install -r requirements-sae.txt
python 13_sae_feature_patching.py --device cpu --cpu-threads 6 --pair-batch-size 12 --output-dir /tmp/ioi-sae-results
```

The command above matches the saved run's CPU settings and writes the rerun to a separate directory. See the [experiment note](results/sae_feature_patching.md) for checkpoint details, output files, and the original eight-prompt sanity check.

### Individual circuit analyses
```bash
# Baseline IOI Logit Difference
python 01_ioi_logit_difference.py

# Direct Logit Attribution (DLA)
python 02_direct_logit_attribution.py

# Residual Stream Activation Patching Sweep
python 03_residual_activation_patching.py

# Head-Level Activation Patching (144 heads)
python 04_head_activation_patching.py

# Head-Component Decomposition (Q, K, V, Pattern)
python 05_head_component_patching.py

# Path Patching to Final Residual
python 06_path_patching_final_resid.py

# Path Patching into S-Inhibition Heads
python 07_path_patching_s_inhibition.py

# Name Mover Writing Projections
python 08_name_mover_copying_evidence.py

# OV Copying Scores (109 names)
python 09_ov_name_copying_scores.py

# Early Head Behavior Classification
python 10_early_head_validation.py

# 26-Head Minimal Circuit Mean Ablation
python 11_minimal_circuit_mean_ablation.py

# Conditional Minimality Scoring
python 12_circuit_minimality_scores.py
```

---

## References

1. **Wang, K., Variengien, A., Conmy, A., Shlegeris, B., & Steinhardt, J.** (2022). *Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small*. arXiv preprint [arXiv:2211.00593](https://arxiv.org/abs/2211.00593).
2. **Elhage, N., Nanda, N., Olsson, C., et al.** (2021). *A Mathematical Framework for Transformer Circuits*. Anthropic Transformer Circuits Thread.
3. **Olsson, C., Elhage, N., Neelakantan, A., et al.** (2022). *In-context Learning and Induction Heads*. Anthropic Transformer Circuits Thread.
4. **Nanda, N.** (2022). *TransformerLens: A Library for Mechanistic Interpretability of Generative Language Models*.
5. **Radford, A., Wu, J., Child, R., et al.** (2019). *Language Models are Unsupervised Multitask Learners*. OpenAI Technical Report.

---

## License

This project is licensed under the [MIT License](LICENSE).
