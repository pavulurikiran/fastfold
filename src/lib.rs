//! A supervised fastText model is linear: logits = O * mean(A[i]) = mean(O * A[i]).
//! So each feature needs only its class scores, not a 100-wide vector. For softmax the
//! scores are shift invariant, so one class is subtracted away: C - 1 numbers per feature.
//! (Zolotov & Kung 2017, arXiv:1702.05531, describe the equivalence.)
mod fasttext;
use fasttext::{features, floats, hash, Loss, Res, Rules};
use memmap2::Mmap;
use numpy::{IntoPyArray, PyArray1};
use pyo3::{exceptions::PyValueError, prelude::*};
use rayon::prelude::*;
use std::{collections::HashSet, fs::File, io::Write, path::Path};

const MAGIC: &[u8; 8] = b"FFOLD\0\0\x02";
const HEADER: usize = 64;

fn map(path: &str) -> Res<Mmap> {
    let f = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    // Safety: read-only map; as with any mmap, the file must not be truncated while open.
    unsafe { Mmap::map(&f) }.map_err(|e| format!("{path}: {e}"))
}

fn width(loss: Loss, classes: usize) -> usize {
    if loss == Loss::Softmax { classes - 1 } else { classes }
}

struct Plan {
    before: usize,
    after: usize,
    classes: usize,
    dim: usize,
}

fn index_bits(words: usize) -> u32 {
    (words / 4).max(1).next_power_of_two().trailing_zeros().min(28)
}

/// Layout: header | labels | bucket index (row u32, key offset u32) | keys (len, bytes)* | scores f32 | CRC-32 of everything before it
fn fold(src: &str, dst: &str) -> Res<Plan> {
    if let (Ok(a), Ok(b)) = (std::fs::canonicalize(src), std::fs::canonicalize(dst)) {
        if a == b {
            return Err("the output would overwrite the original model; choose another name".into());
        }
    }
    let data = map(src)?;
    let m = fasttext::read(&data)?;
    let (classes, dim) = (m.labels.len(), m.dim);
    let w = width(m.loss, classes);
    if w == 0 {
        return Err("model has a single class".into());
    }
    if w >= dim {
        return Err(format!("no gain: {classes} classes need {w} numbers per feature, the model already uses {dim}"));
    }
    if m.words.iter().any(|x| x.len() > 65535) {
        return Err("dictionary word longer than 65535 bytes".into());
    }
    let mut proj: Vec<f64> = m.output.iter().map(|v| *v as f64).collect();
    if m.loss == Loss::Softmax {
        let last = proj[(classes - 1) * dim..].to_vec();
        proj.iter_mut().enumerate().for_each(|(i, v)| *v -= last[i % dim]);
    }
    // Words sorted by hash prefix: position in the prefix group replaces a stored row id.
    let bits = index_bits(m.words.len());
    let mut order: Vec<(u32, u32)> = m.words.iter().enumerate().map(|(i, x)| (hash(x), i as u32)).collect();
    order.par_sort_unstable();
    let slot = |h: u32| (h as u64 >> (32 - bits)) as usize;
    let mut index: Vec<u8> = Vec::with_capacity((1 << bits) * 8 + 8);
    let mut keys: Vec<u8> = vec![];
    let mut next = 0;
    for s in 0..=1usize << bits {
        index.extend((next as u32).to_le_bytes());
        index.extend(u32::try_from(keys.len()).map_err(|_| "dictionary larger than 4 GB")?.to_le_bytes());
        while next < order.len() && slot(order[next].0) == s {
            let key = m.words[order[next].1 as usize];
            keys.extend((key.len() as u16).to_le_bytes());
            keys.extend_from_slice(key);
            next += 1;
        }
    }
    let labels: Vec<u8> = m.labels.iter().flat_map(|l| [&(l.len() as u32).to_le_bytes(), *l].concat()).collect();
    let pad = |n: usize| n.next_multiple_of(64) - n;
    let mut head = MAGIC.to_vec();
    for v in [m.words.len(), classes, w, labels.len(), keys.len()] {
        head.extend((v as u64).to_le_bytes());
    }
    head.extend([bits as u8, (m.loss == Loss::Sigmoid) as u8, 0, 0]);
    // Header is 64 bytes: magic 8, five u64, four flags, then the four text rules packed in 12 bytes.
    head.extend(m.rules.bucket.to_le_bytes());
    head.extend((m.rules.word_ngrams as i16).to_le_bytes());
    head.extend((m.rules.minn as i16).to_le_bytes());
    head.extend((m.rules.maxn as i16).to_le_bytes());
    head.extend([0u8; 2]);
    assert_eq!(head.len(), HEADER);

    let tmp = format!("{dst}.tmp");
    let io = |e: std::io::Error| format!("{dst}: {e}");
    let front = [&head[..], &labels, &index, &keys].concat();
    let front = [&front[..], &vec![0; pad(front.len())]].concat();
    let input = &data[m.input.clone()];
    let nwords = m.words.len();
    let row_of = |r: usize| if r < nwords { order[r].1 as usize } else { r };
    let rows: Vec<usize> = (0..m.rows).collect();
    let write = || -> Res<usize> {
        let mut out = std::io::BufWriter::with_capacity(1 << 20, File::create(&tmp).map_err(io)?);
        let (mut crc, mut size) = (crc32fast::Hasher::new(), 0);
        let mut put = |part: &[u8]| {
            crc.update(part);
            size += part.len();
            out.write_all(part).map_err(io)
        };
        put(&front)?;
        for chunk in rows.chunks(1 << 18) {
        let part: Vec<u8> = chunk
            .par_iter()
            .flat_map_iter(|&r| {
                let at = row_of(r) * dim * 4;
                let row: Vec<f64> = floats(&input[at..at + dim * 4]).map(|v| v as f64).collect();
                let proj = &proj;
                (0..w).flat_map(move |c| {
                    let s: f64 = proj[c * dim..(c + 1) * dim].iter().zip(&row).map(|(a, b)| a * b).sum();
                    (s as f32).to_le_bytes()
                })
            })
            .collect();
            put(&part)?;
        }
        out.write_all(&crc.finalize().to_le_bytes()).map_err(io)?;
        out.into_inner().map_err(|e| e.to_string())?.sync_all().map_err(io)?;
        std::fs::rename(&tmp, Path::new(dst)).map_err(io)?;
        Ok(size + 4)
    };
    let size = write().inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })?;
    Ok(Plan { before: data.len(), after: size, classes, dim })
}

struct Folded {
    data: Mmap,
    rules: Rules,
    sigmoid: bool,
    words: usize,
    width: usize,
    bits: u32,
    labels: Vec<String>,
    label_set: HashSet<Vec<u8>>,
    index: usize,
    keys: std::ops::Range<usize>,
    scores: usize,
}

impl Folded {
    fn open(path: &str) -> Res<Folded> {
        let data = map(path)?;
        if data.len() < HEADER || &data[..8] != MAGIC {
            return Err(format!("{path} is not a fastfold model"));
        }
        let u = |i: usize| u64::from_le_bytes(data[8 + i * 8..16 + i * 8].try_into().unwrap()) as usize;
        let i16_at = |i: usize| i16::from_le_bytes(data[i..i + 2].try_into().unwrap()) as i32;
        let (words, classes, width, label_len, key_len) = (u(0), u(1), u(2), u(3), u(4));
        let (bits, sigmoid) = (data[48] as u32, data[49] == 1);
        let bucket = i32::from_le_bytes(data[52..56].try_into().unwrap());
        let rules = Rules { bucket, word_ngrams: i16_at(56), minn: i16_at(58), maxn: i16_at(60) };
        let bad = || format!("{path} is corrupt");
        let limit = data.len();
        if bits > 28 || bucket < 0 || [words, classes, width, label_len, key_len].iter().any(|v| *v > limit) || width == 0 {
            return Err(bad());
        }
        let index = HEADER + label_len;
        let keys = index + ((1usize << bits) + 1) * 8;
        let scores = (keys + key_len).next_multiple_of(64);
        let cells = (words + bucket as usize).checked_mul(width * 4).ok_or_else(bad)?;
        if scores.checked_add(cells).and_then(|n| n.checked_add(4)) != Some(limit) || width + (!sigmoid) as usize != classes {
            return Err(bad());
        }
        let mut c = fasttext::Cursor { data: &data[..index], at: HEADER };
        let labels = (0..classes)
            .map(|_| {
                let n = c.i32()? as usize;
                Ok(c.take(n)?.to_vec())
            })
            .collect::<Res<Vec<_>>>()?;
        let label_set = labels.iter().cloned().collect();
        let labels = labels.iter().map(|l| String::from_utf8_lossy(l).into_owned()).collect();
        Ok(Folded { rules, sigmoid, words, width, bits, labels, label_set, index, keys: keys..keys + key_len, scores, data })
    }

    fn slot(&self, s: usize) -> (u32, usize) {
        let at = self.index + s * 8;
        let v = |i: usize| u32::from_le_bytes(self.data[at + i..at + i + 4].try_into().unwrap());
        (v(0), v(4) as usize)
    }

    fn lookup(&self, w: &[u8], h: u32) -> Option<u32> {
        let s = (h as u64 >> (32 - self.bits)) as usize;
        let ((mut row, from), (_, to)) = (self.slot(s), self.slot(s + 1));
        let mut group = self.data[self.keys.clone()].get(from..to)?;
        while group.len() >= 2 {
            let n = u16::from_le_bytes([group[0], group[1]]) as usize;
            if group.get(2..2 + n)? == w {
                return Some(row).filter(|r| (*r as usize) < self.words);
            }
            group = &group[2 + n..];
            row += 1;
        }
        None
    }

    /// Class probabilities, computed the way fastText reports them.
    fn probs(&self, text: &str, ids: &mut Vec<u32>, hashes: &mut Vec<u32>) -> Vec<f32> {
        features(text, self.rules, self.words as u32, |w, h| self.lookup(w, h), |w| self.label_set.contains(w), ids, hashes);
        let w = self.width;
        let scores = &self.data[self.scores..];
        let mut sum = vec![0f64; w];
        for (k, &i) in ids.iter().enumerate() {
            #[cfg(target_arch = "x86_64")]
            if let Some(&n) = ids.get(k + 16) {
                use std::arch::x86_64::*;
                // Safety: prefetch never faults; the address is inside the map for valid rows.
                unsafe { _mm_prefetch::<_MM_HINT_T0>(scores.as_ptr().wrapping_add(n as usize * w * 4) as *const i8) };
            }
            let at = i as usize * w * 4;
            for (s, v) in sum.iter_mut().zip(floats(&scores[at..at + w * 4])) {
                *s += v as f64;
            }
        }
        if ids.is_empty() {
            return vec![];
        }
        sum.iter_mut().for_each(|s| *s /= ids.len() as f64);
        if self.sigmoid {
            return sum.iter().map(|x| table_sigmoid(*x as f32)).collect();
        }
        sum.push(0.0);
        let top = sum.iter().cloned().fold(f64::MIN, f64::max);
        let total: f64 = sum.iter().map(|s| (s - top).exp()).sum();
        sum.iter().map(|s| ((s - top).exp() / total) as f32).collect()
    }
}

/// fastText evaluates the sigmoid from a 512-entry table; copy it so thresholds behave the same.
fn table_sigmoid(x: f32) -> f32 {
    if x < -8.0 {
        0.0
    } else if x > 8.0 {
        1.0
    } else {
        let i = ((x + 8.0) * 512.0 / 8.0 / 2.0) as i64;
        let t = (i * 2 * 8) as f32 / 512.0 - 8.0;
        (1.0 / (1.0 + (-t as f64).exp())) as f32
    }
}

fn err(e: String) -> PyErr {
    PyValueError::new_err(e)
}

#[pyfunction]
#[pyo3(name = "fold")]
fn py_fold(py: Python<'_>, src: &str, dst: &str) -> PyResult<(usize, usize, usize, usize)> {
    py.detach(|| fold(src, dst)).map(|p| (p.before, p.after, p.classes, p.dim)).map_err(err)
}

#[pyclass(frozen)]
struct Model(Folded);

#[pymethods]
impl Model {
    #[new]
    fn new(path: &str) -> PyResult<Self> {
        Folded::open(path).map(Model).map_err(err)
    }
    #[getter]
    fn labels(&self) -> Vec<String> {
        self.0.labels.clone()
    }
    /// Does the stored checksum still match? Reads the whole file, so loading does not do it.
    fn intact(&self, py: Python<'_>) -> bool {
        let (body, sum) = self.0.data.split_at(self.0.data.len() - 4);
        py.detach(|| crc32fast::hash(body)) == u32::from_le_bytes(sum.try_into().unwrap())
    }
    /// Probabilities for every (document, class), flattened. Empty documents give NaN.
    fn probs<'py>(&self, py: Python<'py>, texts: Vec<String>, threads: usize) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let c = self.0.labels.len();
        let run = || {
            texts
                .par_iter()
                .map_init(|| (vec![], vec![]), |(a, b), t| self.0.probs(t, a, b))
                .flat_map_iter(|p| if p.is_empty() { vec![f32::NAN; c] } else { p })
                .collect::<Vec<f32>>()
        };
        let out = py.detach(|| match threads {
            0 => Ok(run()),
            n => rayon::ThreadPoolBuilder::new().num_threads(n).build().map(|p| p.install(run)),
        });
        Ok(out.map_err(|e| err(e.to_string()))?.into_pyarray(py))
    }
}

#[pymodule]
fn _fastfold(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Model>()?;
    m.add_function(wrap_pyfunction!(py_fold, m)?)
}
