"""Synthetic inputs only. The tests never fetch a model or run recognition."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from safetensors import safe_open

from persian_karaoke import __main__ as cli
from persian_karaoke.lyrics import Line, Lyrics, Word

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("mode", ["givia", "v412"])
def test_scoring_output_precedes_timing(tmp_path, monkeypatch, capsys, mode):
    path = tmp_path / "silence.wav"
    sf.write(path, np.zeros(1600), 16000)
    monkeypatch.setattr(sys, "argv", ["asr", str(path), "--raw", mode, "--device", "cpu"])

    def fake_recognizer(samples, options):
        expected = cli.ps.GIVIA if mode == "givia" else cli.ps.MODEL_ID
        assert options.model_hf == expected and len(samples) == 1600
        return Lyrics([Line([Word("test")])]), expected, None

    monkeypatch.setattr(cli.transcribe, "transcribe", fake_recognizer)
    cli.main()
    row = json.loads(capsys.readouterr().out)
    assert row == {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "audio": "test"}


def test_scoring_mode_never_reads_an_assisted_input(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["asr", "absent.wav", "--raw", "v412", "--lyrics", "absent.txt"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2


def test_learned_components():
    assert cli.ps.settings()[0]["model"] == cli.ps.GIVIA
    for kind, count in [("acoustic", 574692), ("spacing", 159444)]:
        path = ROOT / "persian_karaoke" / f"persian_{kind}.safetensors"
        with safe_open(str(path), framework="numpy") as data:
            assert sum(data.get_tensor(k).size for k in data.keys()) == count
            assert all(np.isfinite(data.get_tensor(k)).all() for k in data.keys())


def test_aggregate_totals_and_pairing():
    scores = json.loads((ROOT / "results/paired.json").read_text())
    stages = json.loads((ROOT / "results/stages.json").read_text())
    for group, pairs in scores.items():
        for mode, pair in pairs.items():
            a, b = pair["baseline"], pair["current"]
            assert a["recordings"] == b["recordings"] == sum(
                pair[k] for k in ("improved", "tied", "worse")
            )
            assert a["words"] == b["words"]
            assert a["errors"] - b["errors"] == pair["fewer_errors"]
            for score in (a, b):
                assert score["errors"] == sum(score[k] for k in ("substitutions", "deletions", "insertions"))
                assert round(100 * score["errors"] / score["words"], 4) == score["pooled_wer"]
            assert abs(a["average_wer"] - b["average_wer"] - pair["decrease_percentage_points"]) < 0.00011
            key = "audio412" if mode == "audio" else "matched412"
            previous = stages["full_recordings_v412"][group][key]
            assert previous["errors"] == b["errors"]
            assert previous["average_wer"] == b["average_wer"]


def test_public_model_identifier_routes_to_avaznevis(monkeypatch):
    audio = np.zeros(1600, dtype=np.float32)
    assert cli.ps.MODEL_ID == "saostad/avaznevis"

    def recognize(samples, options):
        assert samples is audio
        return "routed"

    monkeypatch.setattr(cli.ps, "recognize", recognize)
    from types import SimpleNamespace

    options = SimpleNamespace(backend="transformers", language="fa", model_hf=cli.ps.MODEL_ID)
    assert cli.transcribe.transcribe(audio, options) == "routed"
