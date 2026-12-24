# fastfold

[![tests](https://github.com/pavulurikiran/fastfold/actions/workflows/test.yml/badge.svg)](https://github.com/pavulurikiran/fastfold/actions/workflows/test.yml)

**Shrink a fastText classifier 14-31x with zero changed predictions, and run it 3-4x faster.**

fastText classifiers are a standard quality and topic filter for LLM pretraining data (DCLM and FineWeb-Edu publish theirs). A typical one is a 2.4 GB file, because each of about six million features
has a 100-number vector. But the model is linear: `output x average(vectors)` equals `average(output x vector)`. So fastfold multiplies
once, ahead of time, and stores only the class scores of each feature. A yes/no classifier needs 1 number per feature instead of 100.

```bash
# not on PyPI yet: this builds it from source and needs Rust (https://rustup.rs)
pip install "fastfold[verify] @ git+https://github.com/pavulurikiran/fastfold"

fastfold fold model.bin model.ffold
fastfold predict model.ffold < docs.jsonl > labelled.jsonl
fastfold verify model.ffold model.bin < docs.jsonl     # compare with the official library on your own text
```

```python
import fastfold
m = fastfold.load("model.ffold")         # instant: the file is memory-mapped and shared between processes
m.predict("some text", k=2)              # same arguments and same numbers as fasttext
m.probs(list_of_texts)                   # (documents, classes) array, all cores
```

## Results

Two public models, 58,428 FineWeb documents each:

| | file | labels that changed | biggest score change |
|---|---|---|---|
| fineweb-edu classifier (6 classes) | 2,501 MB -> **177 MB** | **0** | 0.000006 |
| the same, with fastText's own `.ftz` compression | 383 MB | 5,993 (10%) | 0.63 |
| DCLM eli5 classifier (2 classes) | 2,387 MB -> **78 MB** | **0** | 0.00001 |

Speed and memory on 10,000 full web documents (i5-1340P, 6-class model):

| | load | docs/s, 1 thread | docs/s, 12 threads | private memory per process |
|---|---|---|---|---|
| official fasttext | 4.4 s | 3,802 | - | 2,938 MB |
| fasttext-turbo 0.1.3 | 4-7 s | 5,690 | 22,572 | 2,945 MB |
| **fastfold** | **under 0.1 s** | **18,504** | **70,632** | **8 MB** (plus the 177 MB file, shared by all processes) |

## Limits

- It helps when there are far fewer classes than vector dimensions: quality, topic and spam filters. For language identification with
  hundreds of classes there is nothing to gain, and fastfold says so and stops.
- Hierarchical-softmax models and already quantised `.ftz` files are refused; use the original `.bin`.
- Scores can differ in the sixth decimal because numbers are added in a different order. A document exactly on your cut-off could flip;
  none did in the test above.
- That holds for softmax models, the default. One-vs-all and negative-sampling models read their scores from fastText's coarse sigmoid table, so a
  score can land one step (at most 0.008) away and near-ties can go the other way.
- `Model.intact()` checks the file against its checksum. Loading does not, because that would read the whole file.
- Newlines count as spaces (fastText's Python API refuses them).

The algebra is known: see Zolotov & Kung, [arXiv:1702.05531](https://arxiv.org/abs/1702.05531). fastfold is the converter, the format and the proof on real models.
