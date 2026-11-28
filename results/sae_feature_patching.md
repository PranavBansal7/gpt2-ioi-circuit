# Held-out SAE feature patching

This experiment tests how much of GPT-2 Small's Indirect Object Identification (IOI) logit gap can be recovered by transferring a small set of features from a pretrained sparse autoencoder (SAE). The checkpoint is the 24,576-feature `gpt2-small-res-jb` SAE at `blocks.9.hook_resid_pre` from [jbloom/GPT2-Small-SAEs-Reformatted](https://huggingface.co/jbloom/GPT2-Small-SAEs-Reformatted). The intervention site is END, the last prompt token just before layer 9.

## Protocol

1. Build 156 matched pairs each for development and test. Each split uses its own 13 single-token names and two template families. Each pair swaps the repeated-subject token while keeping the first two name mentions fixed. Score both orientations with each orientation's clean answer labels held fixed across all interventions.
2. Rank SAE features on the development split by their mean signed activation difference (clean minus corrupted) times the decoder-projected gradient of the IO-minus-subject logit gap at the corrupted residual. Freeze the ranking and control sets before evaluating on test.
3. For each feature budget (1, 2, 4, 8, 16), add the selected features' decoded clean-minus-corrupted difference to the original corrupted residual. This preserves the corrupted residual's SAE reconstruction error. Compare against ten same-size random sets matched by nearest development activation count, excluding the ranked features. Also transfer all SAE features and replace the full END residual as reference interventions.
4. Compute normalized recovery as `(patched gap − corrupted gap) / (clean gap − corrupted gap)` using mean logit gaps. Compute L9H9 attention contrast as attention from END to the clean indirect object's first mention minus attention to the clean subject's first mention. Report changes against the corrupted baseline and compute 95% intervals from 2,000 paired-bootstrap resamples, keeping both orientations together.

## Saved CPU results

The clean and corrupted mean logit gaps were +3.252 and −3.252, respectively.

| Intervention | Logit-gap recovery | 95% CI |
| --- | ---: | ---: |
| Top 16 features | **26.1%** | 24.4–27.6% |
| 16 matched random features (mean of 10 draws) | **0.52%** | 0.47–0.58% |
| All SAE features | **32.0%** | 30.0–33.8% |
| Full END residual | **91.5%** | 90.5–92.4% |

The top 16 features raised L9H9 attention to the clean indirect object's first mention by **10.5 percentage points** and lowered attention to the clean subject's first mention by **22.2 points**. The contrast shifted by **32.6 points** (95% CI 28.9–36.2). The patched gap averaged −1.552, and 47 of 312 oriented prompts flipped from favoring the subject to favoring the indirect object among the two candidate names. This intervention establishes a downstream change in both measures. Testing whether L9H9 mediates the logit effect requires a separate head intervention.

The script also reproduced **93.84%** recovery on the original eight-prompt full-residual sanity check. That check uses its original model loading settings and a separate prompt set.

## Reproduce the experiment

From the repository root, install the experiment dependencies and run the CPU configuration used for the saved results.

```bash
python -m pip install -r requirements-sae.txt
python 13_sae_feature_patching.py --device cpu --cpu-threads 6 --pair-batch-size 12 --output-dir /tmp/ioi-sae-results
```

The first run needs access to the pinned GPT-2 and SAE checkpoint files on Hugging Face or a populated local cache. Use `--legacy-only` to run just the eight-prompt sanity check. The default output directory is `results/`. Use `--output-dir` to keep the checked-in outputs intact.

The [results JSON](sae_feature_patching.json) records checkpoint revisions and checksums, runtime versions, split fingerprints, selected features, control sets, and numerical checks against a native model hook. The [figure](sae_feature_patching.png) plots the recovery and attention-contrast results across feature budgets. See the [circuit benchmark notes](benchmark_notes.md) for the separate 26-head mean-ablation results.

## Possible follow-up

A layer-8 MLP transcoder study could start by patching that MLP's output at END and measuring its effects on the IOI logit gap and L9H9 attention.
