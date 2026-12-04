from scripts.run_ensembles import mc_summary_matches


def test_mc_resume_comparison_requires_matching_manifest_and_checkpoint():
    expected = {
        "dataset": "fashion-mnist",
        "split": "test",
        "num_examples": 10000,
        "num_samples_T": 30,
        "split_seed": 42,
        "val_size": 6000,
        "calib_size": 6000,
        "split_indices_sha256": "a" * 64,
        "checkpoint_seed": 42,
        "checkpoint_id": "baseline_seed42@sha256:abc123",
    }
    kwargs = {
        "dataset": "fashion-mnist",
        "split": "test",
        "num_examples": 10000,
        "total_passes": 30,
        "split_seed": 42,
        "val_size": 6000,
        "calib_size": 6000,
        "split_indices_sha256": "a" * 64,
        "checkpoint_ids": {42: "baseline_seed42@sha256:abc123"},
    }

    assert mc_summary_matches(expected, **kwargs)
    assert not mc_summary_matches(
        {**expected, "split_indices_sha256": "b" * 64}, **kwargs
    )
    assert not mc_summary_matches(
        {**expected, "checkpoint_id": "stale-checkpoint"}, **kwargs
    )
