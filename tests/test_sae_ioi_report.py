import unittest

from sae_ioi_report import FEATURE_COUNTS, summarize


class PairedReportTests(unittest.TestCase):
    def test_bootstrap_keeps_both_orientations_and_compares_same_budget(self):
        def observation(gaps, io, subject):
            return {"logit_gap": gaps, "io_attention": [io] * 4, "subject_attention": [subject] * 4}

        clean = observation([1, 2, 3, 2], 0.6, 0.1)
        corrupted = observation([-1, -2, -3, -2], 0.1, 0.4)
        top = observation([3, 1, -3, -1], 0.3, 0.3)
        untouched_draw = observation([-1, -2, -3, -2], 0.1, 0.4)
        stronger_draw = observation([1, -1, -3, -1], 0.2, 0.4)
        observations = {
            "clean": clean,
            "corrupted": corrupted,
            "full_residual": clean,
            "all_features": top,
            "top": dict.fromkeys(FEATURE_COUNTS, top),
            "random": dict.fromkeys(FEATURE_COUNTS, [untouched_draw, stronger_draw]),
        }
        summary = summarize(observations, ["a", "b", "a", "b"], bootstrap_draws=100, seed=23)
        selected = summary["top"]["1"]
        random = summary["random"]["1"]
        comparison = summary["top_minus_random"]["1"]

        # Opposite gaps cancel within each pair. Row-level resampling would give a nonzero interval.
        self.assertEqual(selected["logit_gap"], {"estimate": 0.0, "ci95": [0.0, 0.0]})
        self.assertEqual(selected["normalized_recovery"]["ci95"], [0.5, 0.5])
        self.assertAlmostEqual(selected["subject_to_io_flip_fraction"]["estimate"], 0.5)
        self.assertAlmostEqual(random["normalized_recovery"]["estimate"], 0.125)
        self.assertAlmostEqual(random["clean_io_choice_fraction"]["estimate"], 0.125)
        self.assertAlmostEqual(comparison["normalized_recovery"]["estimate"], 0.375)
        self.assertAlmostEqual(comparison["attention_contrast_change"]["estimate"], 0.25)
        self.assertAlmostEqual(summary["baselines"]["full_residual"]["normalized_recovery"]["estimate"], 1.0)


if __name__ == "__main__":
    unittest.main()
