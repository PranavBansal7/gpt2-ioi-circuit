"""Patch pretrained GPT-2 residual SAE features on held-out IOI prompts."""

import argparse
from collections import defaultdict
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform

import torch

from legacy_ioi_data import ANSWER_NAME_PAIRS, PROMPTS
from sae_ioi_data import build_split
from sae_ioi_patching import decoded_delta, frequency_matched_draws, replace_end, transfer_features
from sae_ioi_report import FEATURE_COUNTS, plot, summarize

SEED = 42
RANDOM_DRAWS = 10
BOOTSTRAP_DRAWS = 2000
LAYER, HEAD = 9, 9
MODEL = "gpt2-small"
GPT2_REPO = "gpt2"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
SAE_RELEASE = "gpt2-small-res-jb"
SAE_ID = "blocks.9.hook_resid_pre"
SAE_REVISION = "57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9"
TEST_MANIFEST_SHA256 = "e2fbecfec455caa062932f247a56782ffaa15d35a030c5d2697a834b92db6f0d"
PATTERN = "blocks.9.attn.hook_pattern"
MODEL_SETTINGS = dict(fold_ln=True, center_writing_weights=True, center_unembed=True,
                      fold_value_biases=True, refactor_factored_attn_matrices=False,
                      default_prepend_bos=True, dtype="float32")
LEGACY_SETTINGS = {**MODEL_SETTINGS, "refactor_factored_attn_matrices": True}


def load_model(device, settings):
    from transformer_lens import HookedTransformer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(GPT2_REPO, revision=GPT2_REVISION, use_fast=True,
                                              add_bos_token=True)
    hf_model = AutoModelForCausalLM.from_pretrained(GPT2_REPO, revision=GPT2_REVISION,
                                                    use_safetensors=True)
    model = HookedTransformer.from_pretrained(MODEL, device=device, tokenizer=tokenizer,
                                              hf_model=hf_model, revision=GPT2_REVISION, **settings)
    return model.eval().requires_grad_(False)


def load_sae(device, cache_dir):
    from huggingface_hub import hf_hub_download
    from sae_lens import SAE
    from sae_lens.toolkit.pretrained_saes_directory import get_pretrained_saes_directory

    release = get_pretrained_saes_directory()[SAE_RELEASE]
    folder = release.saes_map[SAE_ID]
    model_overrides = release.config_overrides["model_from_pretrained_kwargs"]
    if release.model != MODEL or any(MODEL_SETTINGS.get(k) != v for k, v in model_overrides.items()):
        raise ValueError(f"GPT-2 loading settings disagree with the SAE registry: {model_overrides}")
    paths = {filename: Path(hf_hub_download(release.repo_id, f"{folder}/{filename}",
                                           revision=SAE_REVISION, cache_dir=cache_dir))
             for filename in ("sae_weights.safetensors", "cfg.json")}
    config_path = paths["cfg.json"]
    # Load the registered SAE with SAE Lens' compatibility defaults at the pinned revision.
    sae = SAE.load_from_disk(str(config_path.parent), device=device, dtype="float32").eval()
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if (cfg["hook_point"], cfg["model_name"], sae.cfg.d_in, sae.cfg.d_sae) != (SAE_ID, MODEL, 768, 24576):
        raise ValueError("Unexpected model, hook site, or dimensions in the SAE checkpoint")
    preprocessing = {key: getattr(sae.cfg, key) for key in (
        "architecture", "normalize_activations", "apply_b_dec_to_input", "prepend_bos",
        "activation_fn_str", "finetuning_scaling_factor",
    )}
    if preprocessing != dict(architecture="standard", normalize_activations="none",
                             apply_b_dec_to_input=True, prepend_bos=True, activation_fn_str="relu",
                             finetuning_scaling_factor=False):
        raise ValueError(f"Expected a ReLU SAE with an affine decoder and no activation scaling: {preprocessing}")
    checksums = {}
    for filename, path in paths.items():
        digest = sha256()
        with path.open("rb") as checkpoint_file:
            for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
                digest.update(chunk)
        checksums[filename] = digest.hexdigest()
    return sae.requires_grad_(False), {
        "release": SAE_RELEASE, "id": SAE_ID, "repo": release.repo_id, "revision": SAE_REVISION,
        "d_in": sae.cfg.d_in, "d_sae": sae.cfg.d_sae, "dtype": "float32",
        "checkpoint_training_dataset": cfg["dataset_path"], "preprocessing": preprocessing,
        "registry_model_overrides": model_overrides, "sha256": checksums,
    }


@torch.no_grad()
def legacy_sanity(model):
    tokens = model.to_tokens(list(PROMPTS))
    answers = model.to_tokens([name for pair in ANSWER_NAME_PAIRS for name in pair],
                              prepend_bos=False).reshape(-1, 2)
    assert tokens.shape == (8, 15)
    swap = torch.arange(len(tokens), device=tokens.device) ^ 1
    end = torch.full_like(swap, tokens.shape[1] - 1)
    clean_logits, cache = model.run_with_cache(tokens, names_filter=[SAE_ID])
    corrupted_logits = model(tokens[swap])
    patched_logits = model.run_with_hooks(tokens[swap], fwd_hooks=[(
        SAE_ID, lambda residual, hook: replace_end(residual, end, cache[SAE_ID][:, -1])
    )])
    means = []
    for logits in (clean_logits, corrupted_logits, patched_logits):
        selected = logits[:, -1].gather(1, answers)
        means.append((selected[:, 0] - selected[:, 1]).mean().item())
    clean, corrupted, patched = means
    recovery = (patched - corrupted) / (clean - corrupted)
    print(f"Legacy eight-prompt L9 END recovery: {recovery:.4%} (saved: 93.84%)", flush=True)
    if abs(recovery - 0.9384) > 0.001:
        raise ValueError("Legacy L9 END recovery did not reproduce within 0.1 percentage points")
    return dict(clean_gap=clean, corrupted_gap=corrupted, full_residual_gap=patched,
                normalized_recovery=recovery, saved_recovery=0.9384, oriented_prompts=8)


def batches(split, pair_batch_size, device):
    by_length = defaultdict(list)
    for pair in split.pairs:
        by_length[len(pair.views[0].clean_tokens)].append(pair)
    for pairs in by_length.values():
        for start in range(0, len(pairs), pair_batch_size):
            batch = pairs[start:start + pair_batch_size]
            views = [view for pair in batch for view in pair.views]
            tokens = torch.tensor([view.clean_tokens for view in views], device=device)
            answers = torch.tensor([view.answer_tokens for view in views], device=device)
            positions = torch.tensor([view.name_positions for view in views], device=device)
            assert all(view.end == tokens.shape[1] - 1 for view in views)
            yield tokens, answers, positions, [pair.pair_id for pair in batch for _ in pair.views]


def metrics(chosen_logits, end_pattern, positions):
    io_attention, subject_attention = end_pattern.gather(1, positions).unbind(1)
    return dict(logit_gap=chosen_logits[:, 0] - chosen_logits[:, 1],
                io_attention=io_attention, subject_attention=subject_attention)


def get_prefix_cache(model, cache, swap, tokens):
    from transformer_lens.past_key_value_caching import HookedTransformerKeyValueCache

    prefix = HookedTransformerKeyValueCache.init_cache(model.cfg, tokens.device, len(tokens))
    # Causality keeps every earlier token's K/V unchanged by an END-only edit.
    for layer in range(LAYER, model.cfg.n_layers):
        prefix[layer].past_keys = cache[f"blocks.{layer}.attn.hook_k"][swap, :-1].contiguous()
        prefix[layer].past_values = cache[f"blocks.{layer}.attn.hook_v"][swap, :-1].contiguous()
    prefix.freeze()
    return prefix


def forward_tail(model, end, prefix, *, capture_attention):
    kwargs = dict(start_at_layer=LAYER, stop_at_layer=model.cfg.n_layers, past_kv_cache=prefix)
    if capture_attention:
        out, cache = model.run_with_cache(end[:, None], names_filter=[PATTERN], **kwargs)
        return model.ln_final(out[:, 0]), cache[PATTERN][:, HEAD, 0]
    return model.ln_final(model(end[:, None], **kwargs)[:, 0])


def answer_logits(model, normalized_end, answers):
    weights = model.unembed.W_U.T[answers]
    return (weights * normalized_end[:, None]).sum(-1) + model.unembed.b_U[answers]


@torch.no_grad()
def prepare_batch(model, sae, tokens, *, evaluate):
    names = [SAE_ID] + [f"blocks.{layer}.attn.hook_{component}"
                        for layer in range(LAYER, model.cfg.n_layers) for component in ("k", "v")]
    if evaluate:
        names.append(PATTERN)
    final, cache = model.run_with_cache(tokens, names_filter=names, stop_at_layer=model.cfg.n_layers)
    # Batches contain the two opposite orientations of each matched pair side by side.
    swap = torch.arange(len(tokens), device=tokens.device) ^ 1
    clean = cache[SAE_ID][:, -1].contiguous()
    features = sae.encode(clean)
    prefix = get_prefix_cache(model, cache, swap, tokens)
    return clean, features, swap, prefix, final, cache


def rank_features(model, sae, development, pair_batch_size, device):
    scores = torch.zeros(sae.cfg.d_sae, dtype=torch.float64, device=device)
    counts = torch.zeros(sae.cfg.d_sae, dtype=torch.long, device=device)
    for tokens, answers, _, _ in batches(development, pair_batch_size, device):
        clean, features, swap, prefix, _, _ = prepare_batch(model, sae, tokens, evaluate=False)
        corrupted = clean[swap].requires_grad_(True)
        end = forward_tail(model, corrupted, prefix, capture_attention=False)
        logits = answer_logits(model, end, answers)
        gradient, = torch.autograd.grad((logits[:, 0] - logits[:, 1]).sum(), corrupted)
        attribution = (features - features[swap]) * (gradient @ sae.W_dec.T)
        scores += attribution.sum(0, dtype=torch.float64)
        counts += (features > 0).sum(0)
    scores /= 2 * len(development.pairs)
    ranking = torch.argsort(scores, descending=True, stable=True)[:max(FEATURE_COUNTS)]
    return ranking.tolist(), scores[ranking].tolist(), counts.tolist()


def append_metrics(destination, values):
    for key, value in values.items():
        destination[key].extend(value.tolist())


@torch.no_grad()
def evaluate_test(model, sae, test, ranking, controls, pair_batch_size, device):
    observations = {name: defaultdict(list) for name in ("clean", "corrupted", "full_residual", "all_features")}
    observations["top"] = {k: defaultdict(list) for k in FEATURE_COUNTS}
    observations["random"] = {k: [defaultdict(list) for _ in controls] for k in FEATURE_COUNTS}
    checks = dict(empty_max_end_logit_error=0.0, empty_max_head_attention_error=0.0,
                  all_features_max_reconstruction_delta_error=0.0)
    pair_ids = []
    for tokens, answers, positions, ids in batches(test, pair_batch_size, device):
        clean, features, swap, prefix, final, cache = prepare_batch(model, sae, tokens, evaluate=True)
        corrupted = clean[swap]
        feature_delta = features - features[swap]
        clean_logits = model.unembed(model.ln_final(final[:, -1]))
        clean_pattern = cache[PATTERN][:, HEAD, -1]
        append_metrics(observations["clean"], metrics(clean_logits.gather(1, answers), clean_pattern, positions))
        append_metrics(observations["corrupted"], metrics(clean_logits[swap].gather(1, answers),
                                                          clean_pattern[swap], positions))

        empty_end = transfer_features(corrupted, feature_delta, sae.W_dec, [])
        empty, empty_pattern = forward_tail(model, empty_end, prefix, capture_attention=True)
        empty_logits = model.unembed(empty)
        torch.testing.assert_close(empty_end, corrupted, rtol=0, atol=0)
        torch.testing.assert_close(empty_logits, clean_logits[swap], rtol=1e-5, atol=2e-4)
        torch.testing.assert_close(empty_pattern, clean_pattern[swap], rtol=1e-5, atol=1e-5)
        checks["empty_max_end_logit_error"] = max(checks["empty_max_end_logit_error"],
                                                (empty_logits - clean_logits[swap]).abs().max().item())
        checks["empty_max_head_attention_error"] = max(checks["empty_max_head_attention_error"],
                                                      (empty_pattern - clean_pattern[swap]).abs().max().item())

        reconstructions = sae.decode(features)
        all_delta = decoded_delta(feature_delta, sae.W_dec)
        expected_delta = reconstructions - reconstructions[swap]
        torch.testing.assert_close(all_delta, expected_delta, rtol=1e-5, atol=1e-4)
        checks["all_features_max_reconstruction_delta_error"] = max(
            checks["all_features_max_reconstruction_delta_error"], (all_delta - expected_delta).abs().max().item())

        if not pair_ids:
            # Check a nonzero cached-prefix intervention against a native full-model hook.
            edited = corrupted + all_delta
            end_positions = torch.full_like(swap, tokens.shape[1] - 1)
            with model.hooks(fwd_hooks=[(SAE_ID, lambda residual, hook: replace_end(residual, end_positions, edited))]):
                native, native_cache = model.run_with_cache(tokens[swap], names_filter=[PATTERN])
            replay, replay_pattern = forward_tail(model, edited, prefix, capture_attention=True)
            replay_logits = model.unembed(replay)
            torch.testing.assert_close(replay_logits, native[:, -1], rtol=1e-5, atol=2e-4)
            torch.testing.assert_close(replay_pattern, native_cache[PATTERN][:, HEAD, -1], rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(answer_logits(model, replay, answers), replay_logits.gather(1, answers),
                                       rtol=1e-5, atol=2e-4)
            checks["nonzero_native_hook_max_end_logit_error"] = (replay_logits - native[:, -1]).abs().max().item()

        def measure(destination, edited_end):
            normalized, pattern = forward_tail(model, edited_end, prefix, capture_attention=True)
            chosen_logits = answer_logits(model, normalized, answers)
            append_metrics(destination, metrics(chosen_logits, pattern, positions))

        measure(observations["full_residual"], clean)
        measure(observations["all_features"], corrupted + all_delta)
        for k in FEATURE_COUNTS:
            measure(observations["top"][k], transfer_features(corrupted, feature_delta, sae.W_dec, ranking[:k]))
            for draw, features_to_patch in enumerate(controls):
                measure(observations["random"][k][draw], transfer_features(
                    corrupted, feature_delta, sae.W_dec, features_to_patch[:k]))
        pair_ids.extend(ids)
        print(f"Evaluated {len(pair_ids) // 2}/{len(test.pairs)} held-out pairs", flush=True)
    return observations, pair_ids, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cpu-threads", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--pair-batch-size", type=int, default=12)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--sae-cache-dir", type=Path, help="Optional alternate Hugging Face cache for the SAE")
    parser.add_argument("--legacy-only", action="store_true", help="Run just the original eight-prompt sanity check")
    args = parser.parse_args()
    if args.pair_batch_size < 1 or args.cpu_threads < 1:
        parser.error("batch size and CPU thread count must be positive")
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(SEED)

    legacy_model = load_model(args.device, LEGACY_SETTINGS)
    legacy = legacy_sanity(legacy_model)
    del legacy_model
    if args.legacy_only:
        return

    sae, checkpoint = load_sae(args.device, args.sae_cache_dir)
    model = load_model(args.device, MODEL_SETTINGS)
    development = build_split(model.tokenizer, "development", SEED)
    print(f"Ranking features on {len(development.pairs)} development pairs", flush=True)
    ranking, scores, counts = rank_features(model, sae, development, args.pair_batch_size, args.device)
    controls = frequency_matched_draws(ranking, counts, RANDOM_DRAWS, SEED + 1)
    print(f"Frozen feature ranking: {ranking}", flush=True)

    test = build_split(model.tokenizer, "test", SEED)
    test_metadata = test.metadata()
    if test_metadata["pair_manifest_sha256"] != TEST_MANIFEST_SHA256:
        raise ValueError("Tokenized test prompts differ from the frozen test manifest")
    observations, pair_ids, checks = evaluate_test(model, sae, test, ranking, controls, args.pair_batch_size, args.device)
    summary = summarize(observations, pair_ids, bootstrap_draws=BOOTSTRAP_DRAWS, seed=SEED + 2)
    output = {
        "schema_version": 1, "seed": SEED, "device": args.device, "cpu_threads": args.cpu_threads,
        "pair_batch_size": args.pair_batch_size,
        "versions": {"python": platform.python_version(), **{name: version(name) for name in (
            "torch", "transformer-lens", "transformers", "sae-lens", "huggingface-hub", "numpy", "matplotlib")}},
        "model": {"name": MODEL, "repo": GPT2_REPO, "revision": GPT2_REVISION, "settings": MODEL_SETTINGS},
        "sae_checkpoint": checkpoint, "site": SAE_ID, "attention_head": "L9H9",
        "splits": {"development": development.metadata(), "test": test_metadata},
        "legacy_sanity": {**legacy, "model_settings": LEGACY_SETTINGS},
        "ranking": {"selected_feature_ids": ranking, "development_scores": scores,
                    "score": "Mean of signed activation difference times decoder-projected corrupted gap gradient",
                    "development_activation_counts": [counts[i] for i in ranking], "feature_budgets": FEATURE_COUNTS},
        "random_control": {"seed": SEED + 1, "draw_feature_ids": controls,
                           "matching": "Nearest development activation count, excluding selected IDs",
                           "draw_activation_counts": [[counts[i] for i in draw] for draw in controls]},
        "invariant_checks": checks, "summary": summary,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "sae_feature_patching.json"
    figure_path = args.output_dir / "sae_feature_patching.png"
    results_path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot(summary, figure_path)
    for label, stats in {**summary["baselines"], **{f"top {k}": row for k, row in summary["top"].items()}}.items():
        recovery = stats["normalized_recovery"]["estimate"]
        recovery_text = "undefined" if recovery is None else f"{recovery:+.1%}"
        print(f"{label:>14}  gap {stats['logit_gap']['estimate']:+.3f}  recovery {recovery_text}")
    print(f"Wrote {results_path} and {figure_path}")


if __name__ == "__main__":
    main()
