"""Fixtures use synthetic recording digests and short example phrases."""

import json

import pytest

from scripts import givia_wer as wer


def row(n, **values):
    return dict(sha256=f"{n:064x}", **values)


def test_scoring_separate_routes_and_equal_weighting():
    refs = [row(1, text="سلام"), row(2, text="من می‌روم")]
    preds = [
        row(2, audio="من مي روم", assisted="من می‌روم؟"),
        row(1, audio="", assisted="سلام"),
    ]
    results = wer.evaluate(refs, preds)
    assert results["audio"]["average_wer"] == 50
    assert results["audio"]["pooled_wer"] == 25
    assert results["audio"]["deletions"] == 1
    assert results["assisted"]["errors"] == 0
    assert "سلام" not in json.dumps(results, ensure_ascii=False)


def test_strict_four_percent_boundary():
    refs = [row(1, text=" ".join(["روز"] * 25))]
    result = wer.evaluate(refs, [row(1, audio="روز " * 26)])
    assert set(result) == {"audio"}
    assert result["audio"]["insertions"] == 1
    assert result["audio"]["sample_at_most_four_percent"]
    assert result["audio"]["recording_interval"] == [4.0, 4.0]
    assert not wer.evaluate(refs, [row(1, audio="روز " * 27)])["audio"][
        "sample_at_most_four_percent"
    ]


def test_invalid_or_incomplete_sets():
    refs = [row(1, text="یک"), row(2, text="دو")]
    preds = [row(1, audio="یک"), row(2, audio="دو")]
    for invalid in (
        [],
        preds[:1],
        preds * 2,
        [*preds, {}],
        [preds[0], row(2, audio=None)],
    ):
        with pytest.raises((ValueError, TypeError)):
            wer.evaluate(refs, invalid)
    with pytest.raises(TypeError, match="assisted"):
        wer.evaluate(refs, [preds[0], dict(preds[1], assisted="دو")])
    with pytest.raises(ValueError, match="excluded"):
        wer.evaluate(refs, preds, [row(2)])
    with pytest.raises(ValueError, match="nonempty"):
        wer.evaluate([refs[0], row(2, text="؟")], preds)
    with pytest.raises(ValueError, match="Duplicate"):
        wer.evaluate(refs * 2, preds)
    with pytest.raises(ValueError):
        wer.evaluate([], [])


def test_paired_comparison_is_keyed_equal_weight_and_private():
    refs = [row(1, text="یک"), row(2, text="یک دو سه چهار")]
    baseline = [
        row(2, audio="دو سه چهار", assisted="یک دو سه چهار"),
        row(1, audio="", assisted="یک"),
    ]
    preds = [
        row(1, audio="یک", assisted="یک"),
        row(2, audio="سه چهار", assisted="دو سه چهار"),
    ]
    result = wer.evaluate(refs, preds, baseline=baseline)
    assert result == wer.evaluate(refs[::-1], preds[::-1], baseline=baseline[::-1])
    delta = result["audio"]
    assert delta["relative_decrease_percent"] == 60
    assert delta["decrease_percentage_points"] == 37.5
    assert delta["fewer_errors"] == 0
    assert (delta["improved"], delta["tied"], delta["worse"]) == (1, 0, 1)
    assert delta["paired_interval_points"] == [-25.0, 100.0]
    assert result["assisted"]["relative_decrease_percent"] is None
    assert result["assisted"]["decrease_percentage_points"] == -12.5
    encoded = json.dumps(result, ensure_ascii=False)
    assert "چهار" not in encoded and refs[0]["sha256"] not in encoded


def test_paired_inputs_require_same_recordings_and_routes():
    refs = [row(1, text="سلام")]
    preds = [row(1, audio="سلام")]
    with pytest.raises(ValueError, match="Baseline"):
        wer.evaluate(refs, preds, baseline=[])
    with pytest.raises(ValueError, match="Duplicate"):
        wer.evaluate(refs, preds, baseline=preds * 2)
    with pytest.raises(TypeError, match="assisted"):
        wer.evaluate(refs, preds, baseline=[dict(preds[0], assisted="")])
    with pytest.raises(TypeError, match="assisted"):
        wer.evaluate(refs, [dict(preds[0], assisted="")], baseline=preds)
