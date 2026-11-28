import torch

from sae_ioi_patching import frequency_matched_draws, replace_end, transfer_features


def test_feature_transfer_preserves_corrupted_reconstruction_error():
    corrupt = torch.tensor([[10., 20.], [30., 40.]])
    clean_features = torch.tensor([[3., 1., 0.], [0., 2., 4.]])
    corrupt_features = torch.tensor([[1., 0., 2.], [0., 3., 0.]])
    decoder = torch.tensor([[2., 0.], [0., 2.], [1., 1.]])
    bias = torch.tensor([100., -50.])
    delta = clean_features - corrupt_features
    clean_reconstruction = clean_features @ decoder + bias
    corrupt_reconstruction = corrupt_features @ decoder + bias

    torch.testing.assert_close(transfer_features(corrupt, delta, decoder, []), corrupt)
    subset = transfer_features(corrupt, delta, decoder, [2, 0])
    torch.testing.assert_close(subset, torch.tensor([[12., 18.], [34., 44.]]))
    all_features = transfer_features(corrupt, delta, decoder)
    torch.testing.assert_close(all_features - corrupt, clean_reconstruction - corrupt_reconstruction)
    torch.testing.assert_close(all_features - clean_reconstruction, corrupt - corrupt_reconstruction)


def test_patch_replaces_each_rows_end_only():
    corrupt = torch.arange(24).reshape(2, 4, 3)
    end = torch.tensor([2, 3])
    replacement = torch.full((2, 3), -1)
    before = corrupt.clone()
    patched = replace_end(corrupt, end, replacement)
    mask = torch.ones((2, 4), dtype=torch.bool)
    mask[torch.arange(2), end] = False
    assert torch.equal(patched[~mask], replacement)
    assert torch.equal(patched[mask], before[mask])
    assert torch.equal(corrupt, before)


def test_frequency_matched_draws_use_development_counts_and_exclude_ranked_features():
    ranks = [0, 1, 2]
    counts = [2, 5, 20, 2, 2, 5, 5, 19, 1]
    draws = frequency_matched_draws(ranks, counts, 20, seed=43)
    assert draws == frequency_matched_draws(ranks, counts, 20, seed=43)
    assert len({tuple(draw) for draw in draws}) > 1
    for draw in draws:
        assert len(set(draw)) == 3
        assert set(draw).isdisjoint(ranks)
        assert [counts[index] for index in draw] == [2, 5, 19]
