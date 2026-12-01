# GPT-2 Small IOI Circuit

**A mechanistic interpretability study of how GPT-2 Small predicts the indirect object, from attention-head circuits to sparse autoencoder features.**

> When John and Mary went to the shops, John gave the bag to **Mary**.

The indirect object identification (IOI) task asks whether the model prefers **Mary** over **John** at the final prompt token. We measure that preference as `logit(indirect object) − logit(repeated subject)`.

This repository reproduces the 26-head circuit described by Wang et al. using TransformerLens. It then tests whether transferring a small set of features from a pretrained sparse autoencoder (SAE) can shift the model's prediction on prompts with unseen names and templates. [Original IOI study](https://arxiv.org/abs/2211.00593)

- **Head-level result.** Name Mover head **L9H9** contributes **+2.985** to the **+3.552** clean logit gap on the baseline prompts. Corrupting its path to the final residual stream removes **92.2%** of the clean–corrupted gap in the path-patching experiment.
- **Feature-level result.** Patching **16 layer-9 SAE features** recovers **26.1%** of the held-out logit gap, compared with **0.52%** for frequency-matched random features. The same patch shifts L9H9's attention toward the indirect object relative to the subject by **32.6 percentage points**.

[SAE experiment](#held-out-sae-feature-patching) · [Circuit reproduction](#circuit-reproduction) · [Reproduction commands](#reproduce-the-results)

## Held-out SAE feature patching

The experiment uses a pretrained 24,576-feature SAE on the residual stream entering layer 9. Development and test each contain **156 matched prompt pairs** and use disjoint sets of names and template families. Each pair keeps the first two name mentions fixed and swaps the repeated name. Evaluation scores both orientations of the test pairs, for **312 held-out prompts**. [SAE checkpoint](https://huggingface.co/jbloom/GPT2-Small-SAEs-Reformatted)

Features are ranked on development prompts by the product of their clean–corrupted activation difference and the decoder-projected gradient of the logit gap. The ranking and random controls are fixed before testing. The intervention adds the decoded difference for the selected features at the final prompt token, preserving the corrupted residual's SAE reconstruction error.

| Intervention | Held-out logit-gap recovery | 95% paired-bootstrap CI |
| --- | ---: | ---: |
| Top 16 SAE features | **26.1%** | 24.4–27.6% |
| 16 frequency-matched random features, mean of 10 draws | **0.52%** | 0.47–0.58% |
| All SAE features | 32.0% | 30.0–33.8% |
| Full final-token residual patch | 91.5% | 90.5–92.4% |

Recovery measures the change from the corrupted mean logit gap as a fraction of the clean–corrupted gap. The clean, corrupted, and top-16 patched gaps were **+3.252**, **−3.252**, and **−1.552**. The top-16 patch flipped the two-name preference on **47 of 312** prompts. It shifted L9H9's indirect-object versus subject attention contrast by **+32.6 percentage points** (95% CI 28.9–36.2). Establishing whether L9H9 mediates the logit change would require a separate intervention on that head.

![Held-out logit-gap recovery and L9H9 attention shift across SAE feature budgets](results/sae_feature_patching.png)

[Experiment protocol and checkpoint details](results/sae_feature_patching.md) · [Saved results, split fingerprints, selected features, and controls](results/sae_feature_patching.json)

## Circuit reproduction

The proposed circuit spans seven head classes. Duplicate-token, previous-token, and induction heads help track the repeated subject. S-Inhibition heads route information about the subject to final-token Name Movers, which promote the indirect object's logit. Backup Name Movers contribute under ablation, and Negative Name Movers write against the copied name.

| Analysis | Recorded result |
| --- | --- |
| Direct logit attribution | L9H9 contributes **+2.985**, or **84.1%** of the baseline clean logit gap. L10H7 contributes **−1.899**. |
| Component patching | Patching **L8H6's value activations** recovers **31.7%** of the gap, compared with **1.0%** for its attention pattern. For induction head **L5H5**, the attention-pattern patch recovers **34.4%**, and the value patch has a near-zero effect. |
| Path patching | Corrupting **L9H9's path to the final residual** removes **92.2%** of the clean–corrupted gap under the intervention. |
| OV copying | L9H9's isolated output-value map ranks the input name in the top five for **all 109** single-token names. The sign-reversed maps for L10H7 and L11H10 achieve the same score. |
| Template-conditional mean ablation | Keeping the specified **26 head-position nodes** retains **37.91%** of the clean-to-ABC gap in the unified benchmark. |

Direct logit attribution measures the contribution of an observed activation to the clean gap. Patching measures the change under an intervention. The mean-ablation experiment uses a separate ABC reference with three distinct names. An older saved result reports **85.1%** retention, and the exact configuration that produced it remains unresolved. The benchmark notes document the **37.91%** rerun and both sets of baselines.

[Unified benchmark results](results/benchmark_summary.json) · [Historical circuit metrics](results/ioi_circuit_metrics.json) · [Retention configurations and rerun](results/benchmark_notes.md)

## Reproduce the results

### Circuit benchmark and tests

```bash
git clone https://github.com/PranavBansal7/gpt2-ioi-circuit.git
cd gpt2-ioi-circuit
python -m pip install -r requirements.txt
python -m pytest tests/ -v
python run_benchmarks.py
```

The runner prints the benchmark summary. Pass `--save` to write it to `results/benchmark_summary.json`.

### Held-out SAE experiment

```bash
python -m pip install -r requirements-sae.txt
python 13_sae_feature_patching.py --device cpu --cpu-threads 6 --pair-batch-size 12 --output-dir /tmp/ioi-sae-results
```

The first run needs the GPT-2 and SAE checkpoint files from Hugging Face or a populated local cache. The CPU command writes the rerun to a separate directory. Pass `--legacy-only` to run the original eight-prompt residual-patching sanity check. [Full reproduction instructions](results/sae_feature_patching.md#reproduce-the-experiment)

## Repository guide

| Analysis | Entry points |
| --- | --- |
| Task and direct attribution | [01: IOI logit difference](01_ioi_logit_difference.py), [02: direct logit attribution](02_direct_logit_attribution.py) |
| Activation patching | [03: residual stream](03_residual_activation_patching.py), [04: head outputs](04_head_activation_patching.py), [05: head components](05_head_component_patching.py) |
| Path patching | [06: final residual](06_path_patching_final_resid.py), [07: S-Inhibition value inputs](07_path_patching_s_inhibition.py) |
| Head behavior | [08: writing directions](08_name_mover_copying_evidence.py), [09: OV copying](09_ov_name_copying_scores.py), [10: early heads](10_early_head_validation.py) |
| Circuit ablation | [11: template-conditional mean ablation](11_minimal_circuit_mean_ablation.py), [12: conditional minimality](12_circuit_minimality_scores.py) |
| SAE experiment | [13: feature patching](13_sae_feature_patching.py), [prompt construction](sae_ioi_data.py), [intervention helpers](sae_ioi_patching.py), [reporting](sae_ioi_report.py) |

## References and license

- Wang et al., [*Interpretability in the Wild: A Circuit for Indirect Object Identification in GPT-2 Small*](https://arxiv.org/abs/2211.00593)
- Elhage et al., [*A Mathematical Framework for Transformer Circuits*](https://transformer-circuits.pub/2021/framework/index.html)
- Olsson et al., [*In-context Learning and Induction Heads*](https://transformer-circuits.pub/2022/in-context-heads/index.html)
- Radford et al., [*Language Models are Unsupervised Multitask Learners*](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) and [Joseph Bloom's GPT-2 Small SAE checkpoints](https://huggingface.co/jbloom/GPT2-Small-SAEs-Reformatted)

Code is available under the [MIT License](LICENSE).
