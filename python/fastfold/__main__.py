import argparse
import json
import sys
from . import fold, load


def documents(field):
    """(line number, record, text) from JSON lines on stdin. A bad line is an error with its number."""
    for n, line in enumerate(sys.stdin.buffer, 1):
        if not line.strip():
            continue
        try:
            d = json.loads(line)
            text = d[field]
            text.encode("utf-8")
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise ValueError(f"line {n}: no usable text in field {field!r} ({type(e).__name__}: {e})") from None
        yield n, d, text


def verify(m, original, field):
    try:
        import fasttext
    except ImportError:
        sys.exit("verify needs the official library: pip install fastfold[verify]")
    if not m.intact():
        sys.exit("the folded model is damaged (checksum mismatch)")
    ref, n, flips, worst = fasttext.load_model(original), 0, 0, 0.0
    for _, _, text in documents(field):
        text = text.replace("\n", " ")
        want = ref.f.predict(text + "\n", 1, 0.0, "replace")
        got = m.predict(text)
        if not want or not got[0]:
            flips += bool(want) != bool(got[0])
            n += 1
            continue
        n, flips, worst = n + 1, flips + (got[0][0] != want[0][1]), max(worst, abs(float(got[1][0]) - want[0][0]))
    print(f"{n} documents, {flips} different labels, largest score difference {worst:.2e}")
    if flips or not n:
        sys.exit(1)


def predict(m, a):
    batch = []

    def flush():
        for d, l, v in zip(batch, *m.predict([d[a.field] for d in batch])) if batch else ():
            d = {**d, a.label_field: l[0] if l else None, a.score_field: float(v[0]) if l else None}
            # bytes, not text: a redirected Windows console would otherwise use its own code page
            sys.stdout.buffer.write(json.dumps(d, ensure_ascii=False).encode("utf-8") + b"\n")
        batch.clear()

    try:
        for n, d, _ in documents(a.field):
            for f in (a.label_field, a.score_field):
                if f in d:
                    raise ValueError(f"line {n} already has a field {f!r}; choose other names with --label-field and --score-field")
            batch.append(d)
            if len(batch) == 1024:
                flush()
    finally:
        flush()  # keep every good line read before a bad one
        sys.stdout.buffer.flush()


def main(argv=None):
    p = argparse.ArgumentParser("fastfold", description=__import__("fastfold").__doc__)
    s = p.add_subparsers(dest="cmd", required=True)
    c = s.add_parser("fold", help="convert a fastText .bin")
    c.add_argument("model")
    c.add_argument("output")
    c = s.add_parser("predict", help="label JSON lines from stdin")
    c.add_argument("model")
    c.add_argument("--field", default="text")
    c.add_argument("--label-field", default="label")
    c.add_argument("--score-field", default="score")
    c = s.add_parser("verify", help="compare with the official fasttext library on JSON lines from stdin; fails if any label differs")
    c.add_argument("model")
    c.add_argument("original")
    c.add_argument("--field", default="text")
    a = p.parse_args(argv)
    try:
        if a.cmd == "fold":
            r = fold(a.model, a.output)
            return print(f"{r['before'] / 1e6:.0f} MB -> {r['after'] / 1e6:.0f} MB ({r['before'] / r['after']:.1f}x smaller), {r['classes']} classes")
        m = load(a.model)
        return verify(m, a.original, a.field) if a.cmd == "verify" else predict(m, a)
    except ValueError as e:
        sys.exit(f"fastfold: {e}")


if __name__ == "__main__":
    main()
