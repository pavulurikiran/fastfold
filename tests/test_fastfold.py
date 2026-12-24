import json
import random
import struct
import subprocess
import sys
import fasttext
import numpy as np
import pytest
import fastfold

ODD = ["", " ", "\t\t", "a", "</s>", "hello </s> ignored tail", "__label__x word", "ünïcödé नमस्ते తెలుగు 日本語 😀", "x\x00y z\x0bq\x0cw", "a" * 5000,
       " ".join(["spam"] * 3000), "\u00a0nbsp\u2028sep", "word\r", "É é e\u0301"]


def corpus(n, classes, seed=0):
    r = random.Random(seed)
    vocab = ["".join(r.choices("abcdeéकతあ", k=r.randint(1, 7))) for _ in range(600)]
    return [(r.randrange(classes), " ".join(r.choices(vocab[: 200 + 40 * (i % 10)], k=r.randint(1, 60)))) for i in range(n)]


@pytest.fixture(scope="module", params=[
    dict(loss="softmax", wordNgrams=2, bucket=5000),
    dict(loss="softmax", wordNgrams=3, bucket=3000, minn=2, maxn=4),
    dict(loss="ova", wordNgrams=1, bucket=2000, minn=1, maxn=3),
    dict(loss="ova", wordNgrams=2, bucket=2000),
    dict(loss="ns", wordNgrams=1),
], ids=str)
def pair(request, tmp_path_factory):
    d = tmp_path_factory.mktemp("m")
    classes = 5
    (d / "train.txt").write_text("\n".join(f"__label__{c} {t}" for c, t in corpus(1500, classes)), encoding="utf8", newline="\n")
    ref = fasttext.train_supervised(str(d / "train.txt"), dim=16, epoch=3, thread=1, verbose=0, **request.param)
    ref.save_model(str(d / "m.bin"))
    info = fastfold.fold(d / "m.bin", d / "m.ffold")
    assert info["after"] < info["before"]
    return ref, fastfold.load(d / "m.ffold"), d


def official(ref, text, k=-1, t=0.0):
    return ref.f.predict(text + "\n", k, t, "strict")


def test_every_probability_matches_the_official_library(pair):
    ref, m, _ = pair
    texts = [t for _, t in corpus(1000, 5, seed=9)] + ODD
    step = 0.009 if ref.f.getArgs().loss.name != "softmax" else 2e-5  # one step of fastText's sigmoid table
    for text, labels, probs in zip(texts, *m.predict(texts, k=-1)):
        want = {l: p for p, l in official(ref, text)}
        got = dict(zip(labels, probs))
        assert got.keys() == want.keys(), text[:50]
        for name in want:
            assert abs(got[name] - want[name]) < step, (text[:50], name)
        if want and sorted(want.values())[-1] - sorted(want.values())[-2] > 2 * step:
            assert labels[0] == max(want, key=want.get)


def flips(ref, m, texts):
    """Label changes, not counting documents whose two best official scores are within float32 rounding of each other."""
    n = 0
    for t, l in zip(texts, m.predict(texts)[0]):
        if official(ref, t, 1)[0][1] != l[0]:
            p = sorted((x for x, _ in official(ref, t)), reverse=True)
            n += p[0] - p[1] > 2e-6
    return n


def test_top_label_matches_even_on_ties(pair):
    """fastText's sigmoid table saturates, so exact ties are common in ova and ns models."""
    ref, m, _ = pair
    texts = [t for _, t in corpus(2000, 5, seed=11)]
    allowed = 0 if ref.f.getArgs().loss.name == "softmax" else 20  # a score may land one table step away
    assert flips(ref, m, texts) <= allowed


def test_threshold_uses_the_raw_probability(pair):
    ref, m, _ = pair
    if ref.f.getArgs().loss.name != "softmax":
        return
    texts = [t for _, t in corpus(500, 5, seed=12)]
    for t in (1e-5, 0.2, 0.5):
        for x, l in zip(texts, m.predict(texts, k=-1, threshold=t)[0]):
            if min(abs(p - 1e-5 - t) for p, _ in official(ref, x)) > 2e-6:
                assert len(official(ref, x, -1, t)) == len(l)


def train(d, lines, **kw):
    (d / "t.txt").write_text("\n".join(lines), encoding="utf8", newline="\n")
    ref = fasttext.train_supervised(str(d / "t.txt"), dim=16, epoch=3, thread=1, verbose=0, **kw)
    ref.save_model(str(d / "x.bin"))
    return ref


def test_custom_label_prefix_and_version_11(tmp_path):
    ref = train(tmp_path, [f"@{c} {t}" for c, t in corpus(1000, 3)], label="@", wordNgrams=2, bucket=3000, minn=2, maxn=3)
    fastfold.fold(tmp_path / "x.bin", tmp_path / "x.ffold")
    texts = [f"@0 {t} @1 @9" for _, t in corpus(500, 3, seed=2)]
    assert flips(ref, fastfold.load(tmp_path / "x.ffold"), texts) == 0
    raw = bytearray((tmp_path / "x.bin").read_bytes())
    raw[4:8] = struct.pack("<i", 11)
    (tmp_path / "old.bin").write_bytes(raw)
    fastfold.fold(tmp_path / "old.bin", tmp_path / "old.ffold")
    assert flips(fasttext.load_model(str(tmp_path / "old.bin")), fastfold.load(tmp_path / "old.ffold"), texts) == 0


def cli(*a, data=b""):
    return subprocess.run([sys.executable, "-m", "fastfold", *map(str, a)], input=data, capture_output=True)


def test_command_line(pair, tmp_path):
    _, m, d = pair
    good = [{"text": "café తెలుగు 😀", "id": 1}, {"text": "", "id": 2}, {"text": "a b", "id": 3}]
    lines = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in good).encode()
    r = cli("predict", d / "m.ffold", data=lines + b"\n")
    out = [json.loads(x) for x in r.stdout.decode("utf-8").split("\n") if x]
    assert r.returncode == 0 and [x["text"] for x in out] == [x["text"] for x in good] and b"\r" not in r.stdout
    r = cli("predict", d / "m.ffold", data=lines + b'{"nope": 1}\n')
    assert r.returncode == 1 and b"line 4" in r.stderr and len(r.stdout.splitlines()) == 3
    r = cli("predict", d / "m.ffold", data=b'{"text": "a", "score": 9}\n')
    assert r.returncode == 1 and b"--score-field" in r.stderr
    assert cli("verify", d / "m.ffold", d / "m.bin", data=b"").returncode == 1


def test_never_overwrites_its_input_and_detects_damage(pair, tmp_path):
    _, _, d = pair
    before = (d / "m.bin").read_bytes()
    with pytest.raises(ValueError, match="overwrite"):
        fastfold.fold(d / "m.bin", d / ".." / d.name / "m.bin")
    assert (d / "m.bin").read_bytes() == before
    b = bytearray((d / "m.ffold").read_bytes())
    b[-100] ^= 1
    (tmp_path / "bad.ffold").write_bytes(b)
    assert fastfold.load(d / "m.ffold").intact() and not fastfold.load(tmp_path / "bad.ffold").intact()
    (tmp_path / "folder").mkdir()
    with pytest.raises(ValueError):
        fastfold.fold(d / "m.bin", tmp_path / "folder")
    assert not list(tmp_path.glob("*.tmp"))


def test_bad_arguments(pair):
    _, m, _ = pair
    with pytest.raises(TypeError):
        m.probs("a string")
    for k in (0, -2):
        with pytest.raises(ValueError):
            m.predict("a", k=k)


def test_threshold_and_k(pair):
    ref, m, _ = pair
    text = corpus(1, 5, seed=3)[0][1]
    assert len(m.predict(text, k=2)[0]) == 2
    labels, probs = m.predict(text, k=-1, threshold=0.2)
    assert all(p >= 0.2 for p in probs)


def test_threads_do_not_change_results(pair):
    _, m, _ = pair
    texts = [t for _, t in corpus(300, 5, seed=4)]
    assert np.array_equal(m.probs(texts, threads=1), m.probs(texts, threads=7))


def test_damaged_files_are_errors(pair):
    _, _, d = pair
    blob = (d / "m.ffold").read_bytes()
    for cut in (0, 7, 40, 100, len(blob) // 2, len(blob) - 1):
        (d / "bad.ffold").write_bytes(blob[:cut])
        with pytest.raises(ValueError):
            fastfold.load(d / "bad.ffold")
    raw = (d / "m.bin").read_bytes()
    for cut in (3, 50, 500, len(raw) - 5):
        (d / "bad.bin").write_bytes(raw[:cut])
        with pytest.raises(ValueError):
            fastfold.fold(d / "bad.bin", d / "out.ffold")
        assert not (d / "out.ffold").exists()


def test_refuses_models_it_cannot_help(tmp_path):
    (tmp_path / "t.txt").write_text("\n".join(f"__label__{c} {t}" for c, t in corpus(400, 12)), encoding="utf8", newline="\n")
    for kw, why in ((dict(dim=8), "no gain"), (dict(dim=16, loss="hs"), "hierarchical")):
        fasttext.train_supervised(str(tmp_path / "t.txt"), epoch=1, thread=1, verbose=0, **kw).save_model(str(tmp_path / "m.bin"))
        with pytest.raises(ValueError, match=why):
            fastfold.fold(tmp_path / "m.bin", tmp_path / "o")
