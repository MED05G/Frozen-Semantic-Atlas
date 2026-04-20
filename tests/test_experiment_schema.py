from frozen_semantic_atlas.experiment import (
    build_experiment_report,
    resolve_operating_threshold,
    validate_experiment_report,
)


def test_experiment_report_has_canonical_shape() -> None:
    report = build_experiment_report(
        run_name="demo",
        config={"seed": 42},
        dataset={"train": {"samples": 10}},
        validation={"best_threshold": 0.3},
        test={"threshold": 0.3, "f1": 0.5, "precision": 0.6, "recall": 0.4, "auroc": 0.7, "auprc": 0.5},
        artifacts={"metrics_path": "results/train_metrics.json"},
    )
    validate_experiment_report(report)
    assert report["schema_version"] == "frozen-semantic-atlas-exp-v1"
    assert report["validation"]["best_threshold"] == 0.3


def test_resolve_operating_threshold_prefers_validation_metrics() -> None:
    threshold, source = resolve_operating_threshold(
        threshold_override=None,
        metrics_payload={"validation": {"best_threshold": 0.26}},
    )
    assert threshold == 0.26
    assert source == "validation_metrics"
