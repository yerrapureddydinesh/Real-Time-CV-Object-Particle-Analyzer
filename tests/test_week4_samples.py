"""Integration tests for the 6-sample evaluation suite."""

from pathlib import Path

from src.evaluate import evaluate_sample_suite


def test_evaluate_sample_suite_matches_expected_counts(tmp_path: Path) -> None:
    results = evaluate_sample_suite(samples_dir=tmp_path)

    assert len(results) == 6
    by_name = {row["filename"]: row for row in results}

    for row in results:
        assert row["detected"] == row["expected"], f"Mismatch on {row['filename']}: {row}"
        assert row["elapsed_ms"] > 0

    # Elongated crystals should clearly show high aspect ratio compared to circular samples.
    assert by_name["sample_elongated_crystals.png"]["mean_ar"] > 2.5
    assert by_name["sample_separated.png"]["mean_ar"] < 1.2
