import json

from sage_reeval import report


def _write(root, model, bench, seed, parts_by_id, primary="acc"):
    d = root / model / bench / f"seed{seed}"
    d.mkdir(parents=True)
    with (d / "scores.jsonl").open("w") as f:
        for item_id, parts in parts_by_id.items():
            f.write(json.dumps({"id": item_id, "parts": parts}) + "\n")
    (d / "metrics.json").write_text(json.dumps({"primary_metric": primary, "diagnostics": {
        "truncated_rate": 0.1, "completion_tokens_mean": 1000.0}}))


def test_summary_and_paired_difference(tmp_path):
    for seed in (0, 1):
        _write(tmp_path, "ref", "toy", seed, {str(i): {"acc": [1, 1]} for i in range(40)})
        _write(tmp_path, "other", "toy", seed, {str(i): {"acc": [i % 2, 1]} for i in range(40)})
    _write(tmp_path, "_gold-test", "toy", 0, {"0": {"acc": [1, 1]}})

    text, summary = report.build_summary(tmp_path, reference="ref", n_boot=1000)
    assert set(summary["toy"]) == {"ref", "other"}  # "_" directories are not models
    assert summary["toy"]["ref"]["acc"]["seed_mean"] == 1.0
    assert summary["toy"]["other"]["acc"]["pooled"] == 0.5
    diff = summary["toy"]["other"]["vs_reference"]["acc"]
    assert diff["diff"] == -0.5 and diff["hi"] < 0
    assert "| other | acc | -50.0 |" in text
