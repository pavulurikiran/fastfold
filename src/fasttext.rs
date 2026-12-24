//! Reader for fastText's .bin layout and its exact text-to-feature rules.
use std::ops::Range;

pub type Res<T> = Result<T, String>;

pub struct Cursor<'a> {
    pub data: &'a [u8],
    pub at: usize,
}
impl<'a> Cursor<'a> {
    pub fn take(&mut self, n: usize) -> Res<&'a [u8]> {
        let end = self.at.checked_add(n).filter(|e| *e <= self.data.len()).ok_or("file is truncated")?;
        let s = &self.data[self.at..end];
        self.at = end;
        Ok(s)
    }
    pub fn i32(&mut self) -> Res<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    pub fn i64(&mut self) -> Res<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

/// The parts of the training arguments that change how text becomes features.
#[derive(Clone, Copy)]
pub struct Rules {
    pub word_ngrams: i32,
    pub bucket: i32,
    pub minn: i32,
    pub maxn: i32,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Loss {
    Softmax,
    Sigmoid,
}

pub struct Bin<'a> {
    pub rules: Rules,
    pub loss: Loss,
    pub dim: usize,
    pub words: Vec<&'a [u8]>,
    pub labels: Vec<&'a [u8]>,
    pub input: Range<usize>,
    pub rows: usize,
    pub output: Vec<f32>,
}

pub fn floats(b: &[u8]) -> impl Iterator<Item = f32> + '_ {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()))
}

pub fn read(data: &[u8]) -> Res<Bin<'_>> {
    let mut c = Cursor { data, at: 0 };
    if c.i32()? != 793712314 {
        return Err("not a fastText .bin model".into());
    }
    let version = c.i32()?;
    if !(11..=12).contains(&version) {
        return Err(format!("unsupported fastText model version {version}"));
    }
    let a = (0..12).map(|_| c.i32()).collect::<Res<Vec<_>>>()?;
    c.take(8)?;
    if a[7] != 3 {
        return Err("only supervised (classifier) models can be folded".into());
    }
    let loss = match a[6] {
        3 => Loss::Softmax,
        2 | 4 => Loss::Sigmoid,
        _ => return Err("hierarchical softmax models cannot be folded".into()),
    };
    let rules = Rules { word_ngrams: a[5], bucket: a[8], minn: a[9], maxn: if version == 11 { 0 } else { a[10] } }; // fastText ignores subwords in old classifiers
    let (size, nwords, nlabels) = (c.i32()?, c.i32()?, c.i32()?);
    c.i64()?;
    if c.i64()? >= 0 {
        return Err("pruned or quantised (.ftz) models cannot be folded; use the original .bin".into());
    }
    if size < 0 || nwords < 0 || nlabels < 1 || nwords.checked_add(nlabels) != Some(size) {
        return Err("corrupt dictionary".into());
    }
    let (mut words, mut labels) = (vec![], vec![]);
    for _ in 0..size {
        let rest = &data[c.at..];
        let len = rest.iter().position(|b| *b == 0).ok_or("corrupt dictionary")?;
        c.at += len + 1;
        c.take(8)?;
        let is_label = c.take(1)?[0] == 1;
        if is_label { &mut labels } else { &mut words }.push(&rest[..len]);
    }
    if words.len() != nwords as usize {
        return Err("corrupt dictionary".into());
    }
    if c.take(1)?[0] != 0 {
        return Err("quantised models cannot be folded; use the original .bin".into());
    }
    let (rows, dim) = (c.i64()? as usize, c.i64()? as usize);
    let bytes = rows.checked_mul(dim).and_then(|n| n.checked_mul(4)).ok_or("corrupt matrix")?;
    let start = c.at;
    c.take(bytes)?;
    c.take(1)?;
    let (orows, odim) = (c.i64()? as usize, c.i64()? as usize);
    if orows != labels.len() || odim != dim || rows != words.len() + rules.bucket.max(0) as usize || dim == 0 || rows == 0 {
        return Err("matrix shape does not match the dictionary".into());
    }
    let size = orows.checked_mul(dim).and_then(|n| n.checked_mul(4)).ok_or("corrupt matrix")?;
    let output = floats(c.take(size)?).collect();
    Ok(Bin { rules, loss, dim, words, labels, input: start..start + bytes, rows, output })
}

pub const EOS: &[u8] = b"</s>";
const LABEL: &[u8] = b"__label__";

/// FNV-1a over *signed* chars, as fastText computes it.
pub fn hash(w: &[u8]) -> u32 {
    w.iter().fold(2166136261u32, |h, b| (h ^ (*b as i8 as i32 as u32)).wrapping_mul(16777619))
}

fn is_space(b: u8) -> bool {
    matches!(b, b' ' | b'\n' | b'\r' | b'\t' | 0x0b | 0x0c | 0)
}

/// Turn one document into feature rows. `lookup` maps (word, hash) to its row, `base` is the first bucket row.
/// Label names inside the text are skipped, whatever prefix the model was trained with.
pub fn features(text: &str, r: Rules, base: u32, lookup: impl Fn(&[u8], u32) -> Option<u32>, is_label: impl Fn(&[u8]) -> bool, out: &mut Vec<u32>, hashes: &mut Vec<u32>) {
    out.clear();
    hashes.clear();
    let bucket = r.bucket as u64;
    let words = text.as_bytes().split(|b| is_space(*b)).filter(|w| !w.is_empty());
    // fastText stops reading at a literal end-of-sentence token
    let mut ended = false;
    for w in words.chain([EOS]) {
        if ended {
            break;
        }
        ended = w == EOS;
        let h = hash(w);
        let row = lookup(w, h);
        if row.is_none() && (w.starts_with(LABEL) || is_label(w)) {
            continue;
        }
        out.extend(row);
        if r.maxn > 0 && bucket > 0 && w != EOS {
            subwords(w, r, base, out);
        }
        hashes.push(h);
    }
    if bucket == 0 {
        return;
    }
    for i in 0..hashes.len() {
        let mut h = hashes[i] as i32 as u64;
        for j in i + 1..hashes.len().min(i + r.word_ngrams.max(1) as usize) {
            h = h.wrapping_mul(116049371).wrapping_add(hashes[j] as i32 as u64);
            out.push(base + (h % bucket) as u32);
        }
    }
}

fn subwords(w: &[u8], r: Rules, base: u32, out: &mut Vec<u32>) {
    let mut s = Vec::with_capacity(w.len() + 2);
    s.push(b'<');
    s.extend_from_slice(w);
    s.push(b'>');
    let tail = |b: u8| b & 0xC0 == 0x80;
    for i in 0..s.len() {
        if tail(s[i]) {
            continue;
        }
        let (mut j, mut n) = (i, 1);
        while j < s.len() && n <= r.maxn {
            j += 1;
            while j < s.len() && tail(s[j]) {
                j += 1;
            }
            if n >= r.minn && !(n == 1 && (i == 0 || j == s.len())) {
                out.push(base + hash(&s[i..j]) % r.bucket as u32);
            }
            n += 1;
        }
    }
}
