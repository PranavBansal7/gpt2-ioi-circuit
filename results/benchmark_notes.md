# 26-head circuit retention

These figures describe the circuit reproduction in script 11 and the unified runner. The [held-out SAE experiment](sae_feature_patching.md) uses script 13, a different prompt split, and a clean–corrupted logit-gap denominator.

Both saved values use `100 × (circuit − ABC) / (full clean − ABC)` with the scores below. The runner prints this computed value for the run at hand.

| Saved result | Full clean gap | Circuit gap | ABC gap | Retention |
| --- | ---: | ---: | ---: | ---: |
| [Unified benchmark](benchmark_summary.json) | +3.770689 | +1.237632 | −0.309077 | 37.91% |
| [Historical circuit metrics](ioi_circuit_metrics.json) | +3.551880 | +2.971167 | −0.343855 | 85.1% |

The unified runner takes its data and ablation settings from script 11. Its eight clean prompts always introduce the repeated subject first. The seed-42 reference set contains 48 ABC prompts, with 12 per template. The ablation keeps the 26 specified heads at their assigned positions and replaces other head outputs with template-specific ABC means. The ABC **gap** uses the first eight reference prompts, which all come from the first template, scored against the eight clean prompts' answer labels. GPT-2 Small is loaded with layer norm folding, weight centering, and attention refactoring enabled. [Runner](../run_benchmarks.py) · [Script 11](../11_minimal_circuit_mean_ablation.py)

An offline rerun of the unified configuration on CPU with PyTorch 2.6.0 and TransformerLens 2.16.1 gave gaps of +3.770688, +1.237624, and −0.309078, for 37.91% retention. Replacing only its clean prompts with the original baseline prompts reproduced the historical clean gap (+3.551876) and gave a +1.053409 circuit gap, an unchanged −0.309078 ABC gap, and 35.29% retention. The original prompts fix the order of the first two names and swap only the repeated subject. [Original IOI baseline](../01_ioi_logit_difference.py)

Both saved files first appear in commit `62ac723`. The historical circuit metrics list −0.343855 as a separate baseline metric. The exact ABC prompt set and ablation configuration that produced the historical +2.971167 circuit gap remain unresolved.

Run the circuit benchmark by itself from the repository root.

```bash
python -c "import torch; import run_benchmarks as b; torch.set_num_threads(3); b.benchmark_minimal_circuit(b.load_model())"
```
