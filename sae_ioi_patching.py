"""Feature-space interventions and matched controls for the IOI experiment."""

import numpy as np
import torch


def decoded_delta(feature_delta, decoder, feature_ids=None):
    """Decode a subset of clean-minus-corrupted activations in residual units."""
    if feature_ids is None:
        return feature_delta @ decoder
    ids = torch.as_tensor(feature_ids, dtype=torch.long, device=decoder.device)
    return feature_delta.index_select(-1, ids) @ decoder.index_select(0, ids)


def transfer_features(corrupted_end, feature_delta, decoder, feature_ids=None):
    """Keep the corrupted residual and add the selected decoder contributions."""
    return corrupted_end + decoded_delta(feature_delta, decoder, feature_ids)


def replace_end(residual, end_positions, replacement):
    """Return a patched residual stream without mutating the input activation."""
    patched = residual.clone()
    patched[torch.arange(len(residual), device=residual.device), end_positions] = replacement
    return patched


def frequency_matched_draws(ranking, activation_counts, draws, seed):
    """Draw same-size nested controls, matching development activation counts.

    Sample uniformly among exact matches when available. Otherwise sample among
    the nearest ties by absolute count difference. Exclude all ranked features
    and draw without replacement within each control set.
    """
    counts = np.asarray(activation_counts, dtype=np.int64)
    excluded = np.zeros(len(counts), dtype=bool)
    excluded[list(ranking)] = True
    rng = np.random.default_rng(seed)
    controls = []
    for _ in range(draws):
        available = ~excluded.copy()
        control = []
        for feature in ranking:
            distances = np.abs(counts - counts[feature])
            nearest = distances[available].min()
            chosen = int(rng.choice(np.flatnonzero(available & (distances == nearest))))
            control.append(chosen)
            available[chosen] = False
        controls.append(control)
    return controls
