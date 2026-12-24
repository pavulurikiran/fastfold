"""One engine per process so memory is honest: compare.py {fastfold|official|turbo} MODEL PARQUET N THREADS [labels.npz]

Windows only as written (it reads private memory). Needs: pip install psutil pyarrow, and fasttext or fasttext-turbo for the rivals"""
import os, sys, time
import numpy as np, psutil, pyarrow.parquet as pq

engine, path, data, n, threads = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
texts = [t.replace("\n", " ") for t in next(pq.ParquetFile(data).iter_batches(batch_size=n, columns=["text"])).column(0).to_pylist()]
mb = sum(len(t.encode()) for t in texts) / 1e6
base = psutil.Process().memory_info().private; t = time.perf_counter()
if engine == "fastfold":
    import fastfold; m = fastfold.load(path); run = lambda x: m.probs(x, threads=threads)
else:
    import fasttext; m = fasttext.load_model(path); names = m.get_labels(on_unicode_error="replace")
    def run(x):
        if engine == "turbo": l, p = m.predict(x, k=1, threads=threads)
        else: r = [m.f.predict(s + "\n", 1, 0.0, "strict")[0] for s in x]; l, p = [[b] for _, b in r], [[a] for a, _ in r]
        return l, p
load = time.perf_counter() - t; run(texts[:200]); t = time.perf_counter(); out = run(texts); sec = time.perf_counter() - t
mem = psutil.Process().memory_info()
print(f"{engine:9} {os.path.basename(path)[:22]:22} threads {threads:2}  load {load:5.2f}s  {len(texts) / sec:7.0f} docs/s  {mb / sec:6.1f} MB/s  private {(mem.private - base) / 1e6:6.0f} MB  peak working set {mem.peak_wset / 1e6:6.0f} MB", flush=True)
if len(sys.argv) > 6:
    if engine == "fastfold": lab = np.array(m.labels)[out.argmax(1)]; sc = out.max(1)
    else: lab = np.array([a[0] for a in out[0]]); sc = np.array([a[0] for a in out[1]], np.float32) - 1e-5
    np.savez(sys.argv[6], lab=lab, sc=sc)
