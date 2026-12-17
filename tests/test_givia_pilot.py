"""Small, synthetic fixtures only. No access to local audio, the Hub or MPS."""

import json
import sqlite3

import torch

from scripts.givia_singing_pilot import Clip, LoRA, catalog, key, paired, partition


def test_only_applied_matching_sources_and_reliable_alignments(tmp_path):
    db = sqlite3.connect(tmp_path / "karaoke.db")
    db.executescript("""
    create table songs(id, artist, duration, lyrics_version, language, status);
    create table lyrics(song_id, version, data, source, note);
    create table reference_lyrics(song_id, text, provider, score, used);
    create table steps(song_id, name, status, detail);
    """)
    text = "من برای آزمایش این جمله را نوشته ام"
    lines = [{"start": 1, "end": 9, "words": [{"text": text}]}]
    for i in range(6):
        db.execute("insert into songs values(?,?,10,3,'fa','ready')", (i, "خواننده"))
        db.execute(
            "insert into lyrics values(?,3,?,'aligner','words checked with LRCLIB')",
            (i, json.dumps({"lines": lines})),
        )
        db.execute(
            "insert into reference_lyrics values(?,?,'lrclib',?,?)",
            (i, text if i != 1 else "متن دیگری", 0.85 if i == 2 else 0.95, int(i != 3)),
        )
        db.execute(
            "insert into steps values(?,'align','done',?)",
            (
                i,
                json.dumps(
                    {
                        "version": 2 if i == 4 else 3,
                        "kept_lines": [1] if i == 5 else [],
                        "dropped_unheard": [],
                    }
                ),
            ),
        )
    db.commit()
    db.close()
    pool, _, counts = catalog(tmp_path)
    assert list(pool) == [0]
    assert counts == {
        "eligible": 1,
        "no_source": 1,
        "weak_match": 1,
        "no_passage": 1,
        "uncertain_alignment_or_artist": 2,
    }


def test_partition_excludes_other_performances_of_reserved_material():
    pool = {
        str(i): [Clip(str(i), str(i // 2), 1, 9, str(i) * 30, 0, 10)] for i in range(16)
    }
    refs = {s: (key(clips[0].text), "lrclib") for s, clips in pool.items()}
    train, test, _ = partition(pool, refs)
    duplicate = train[0].song
    refs[duplicate] = refs[test[0].song]
    train, test, _ = partition(pool, refs)
    assert duplicate not in {c.song for c in train}
    assert not {c.artist for c in train} & {c.artist for c in test}


def test_adapter_starts_identical_and_base_stays_frozen():
    base = torch.nn.Linear(4, 4).requires_grad_(False)
    x = torch.ones(2, 4)
    model = LoRA(base)
    assert torch.equal(model(x), base(x))
    model(x).sum().backward()
    assert base.weight.grad is None
    assert model.up.weight.grad is not None


def test_paired_scores_use_total_characters_and_ignore_spacing():
    stats = paired(["تنها", "مردم"], ["تنها", "مرد"], ["تن ها", "مردم"], ["a", "b"])
    assert stats["cer_pct"] == [12.5, 0.0]
    assert stats["better"] == 1 and stats["tied"] == 1
