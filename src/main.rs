//! 06-rag-codebase: offline code search. Indexes source files recursively,
//! chunks on function/block boundaries, ranks with TF-IDF over split
//! identifiers. No crates, no network.
use std::collections::HashMap;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::hash::{BuildHasherDefault, Hasher};
use std::io::Read as _;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::rc::Rc;

const EXTS: &[&str] = &[
    "rs", "py", "js", "ts", "tsx", "go", "java", "c", "h", "cpp", "hpp", "rb", "md",
];
const SKIP_DIRS: &[&str] = &["target", ".git", "node_modules", "__pycache__", ".venv"];
const MAX_CHUNK_LINES: usize = 60;
const MAX_FILE_BYTES: u64 = 512_000;

/// FxHash-style hasher. The default SipHash is needlessly expensive for the
/// millions of short term lookups indexing does, and its DoS resistance buys
/// nothing here: keys come from the user's own local files, not a network.
#[derive(Default)]
struct FastHasher {
    hash: usize,
}

impl FastHasher {
    fn add(&mut self, word: usize) {
        const SEED: usize = 0x517c_c1b7_2722_0a95_u64 as usize;
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(SEED);
    }
}

impl Hasher for FastHasher {
    fn finish(&self) -> u64 {
        self.hash as u64
    }

    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut buf = [0u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            self.add(u64::from_le_bytes(buf) as usize);
        }
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

#[derive(Debug)]
struct CodeChunk {
    file: Rc<str>,
    start_line: usize, // 1-based
    end_line: usize,
    symbol: String,
    /// `split_identifier(symbol)`, computed once instead of per build/search.
    symbol_terms: Vec<String>,
    /// Whole file text, shared by its chunks; `range` is this chunk's slice.
    /// Avoids copying every chunk's text out of the file.
    source: Rc<String>,
    range: Range<usize>,
    /// Term frequencies within the chunk. Search only ever looks up the
    /// handful of query terms, so counts beat storing every occurrence.
    term_counts: FastMap<String, u32>,
    /// Length-normalisation divisor, precomputed for search.
    norm: f64,
}

impl CodeChunk {
    fn text(&self) -> &str {
        &self.source[self.range.clone()]
    }
}

/// Scan `text` for searchable terms, calling `f` on each lowercased term
/// (return `false` to stop early). Splits on non-alphanumerics and camelCase
/// boundaries: `parse_httpRequest` / `HTTPServer` -> parse/http/request,
/// http/server. Terms of length <= 1 are dropped.
///
/// One pass with a single reused buffer: no per-word `Vec<char>`, no
/// per-token allocation unless the caller keeps the term.
fn for_each_term(text: &str, mut f: impl FnMut(&str) -> bool) {
    let mut cur = String::new();
    let mut prev: Option<char> = None;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if !c.is_alphanumeric() {
            if cur.len() > 1 && !f(&cur) {
                return;
            }
            cur.clear();
            prev = None;
            continue;
        }
        let boundary = c.is_uppercase()
            && prev.map_or(false, |p| {
                p.is_lowercase()
                    || (p.is_uppercase()
                        && chars.peek().map_or(false, |n| n.is_lowercase()))
            });
        if boundary {
            if cur.len() > 1 && !f(&cur) {
                return;
            }
            cur.clear();
        }
        if c.is_ascii() {
            cur.push(c.to_ascii_lowercase());
        } else {
            cur.extend(c.to_lowercase());
        }
        prev = Some(c);
    }
    if cur.len() > 1 {
        f(&cur);
    }
}

/// Split `parse_httpRequest` / `HTTPServer` into searchable words.
fn split_identifier(word: &str) -> Vec<String> {
    let mut out = Vec::new();
    for_each_term(word, |t| {
        out.push(t.to_string());
        true
    });
    out
}

fn terms_of(text: &str) -> Vec<String> {
    split_identifier(text)
}

/// Heuristic: does this line open a new function / type / block?
fn block_symbol(line: &str) -> Option<String> {
    let t = line.trim();
    // Dispatch on the first byte so most lines try zero prefixes instead of
    // all seventeen. Prefixes sharing a first byte are mutually exclusive,
    // so this matches trying them in the original order.
    let prefixes: &[&str] = match t.as_bytes().first()? {
        b'f' => &["fn ", "function ", "func "],
        b'p' => &["pub fn ", "pub async fn ", "pub struct ", "pub enum ", "pub trait "],
        b'a' => &["async fn ", "async def "],
        b'd' => &["def "],
        b'c' => &["class "],
        b's' => &["struct "],
        b'e' => &["enum "],
        b'i' => &["impl ", "interface "],
        b't' => &["trait ", "type "],
        b'l' | b'#' => &[],
        _ => return None,
    };
    for p in prefixes {
        if let Some(rest) = t.strip_prefix(p) {
            let end = rest
                .find(|c: char| !(c.is_alphanumeric() || c == '_'))
                .unwrap_or(rest.len());
            if end > 0 {
                return Some(rest[..end].to_string());
            }
        }
    }
    // JS/TS arrow / method style: `const handleClick = (...) =>`
    if (t.starts_with("const ") || t.starts_with("let ")) && t.contains("=>") {
        if let Some(name) = t.split_whitespace().nth(1) {
            return Some(name.trim_end_matches('=').to_string());
        }
    }
    // Markdown heading = a documentation block.
    if t.starts_with("# ") || t.starts_with("## ") {
        return Some(t.trim_start_matches('#').trim().to_string());
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn flush_chunk(
    chunks: &mut Vec<CodeChunk>,
    file: &Rc<str>,
    source: &Rc<String>,
    start_line: usize,
    end_line: usize,
    range: Range<usize>,
    symbol: &str,
) {
    if end_line <= start_line {
        return;
    }
    // Drop the final line terminator so the slice matches the old
    // join-of-lines body (in particular, a trailing blank line must not
    // become an extra empty snippet line).
    let mut end = range.end;
    if source[..end].ends_with('\n') {
        end -= 1;
        if source[..end].ends_with('\r') {
            end -= 1;
        }
    }
    let range = range.start..end;
    let body = &source[range.clone()];
    if body.trim().is_empty() {
        return;
    }
    let mut term_counts: FastMap<String, u32> =
        FastMap::with_capacity_and_hasher((body.len() / 24).clamp(8, 256), Default::default());
    let mut term_len = 0usize;
    for_each_term(body, |t| {
        term_len += 1;
        // Only allocate a String for a term new to this chunk; repeats are
        // a borrowed lookup + increment.
        match term_counts.get_mut(t) {
            Some(n) => *n += 1,
            None => {
                term_counts.insert(t.to_string(), 1);
            }
        }
        true
    });
    chunks.push(CodeChunk {
        file: Rc::clone(file),
        start_line: start_line + 1,
        end_line,
        symbol: symbol.to_string(),
        symbol_terms: split_identifier(symbol),
        source: Rc::clone(source),
        range,
        norm: (term_len as f64).sqrt().max(1.0) / 4.0,
        term_counts,
    });
}

/// Chunk a file: new chunk at each block opener, hard cap on lines so a
/// giant function still yields retrievable pieces. Leading lines before the
/// first symbol become a `<preamble>` chunk.
fn chunk_into(file: &Rc<str>, source: &Rc<String>, chunks: &mut Vec<CodeChunk>) {
    let mut start = 0usize; // 0-based line index of current chunk
    let mut start_byte = 0usize;
    let mut symbol = "<preamble>".to_string();
    let mut offset = 0usize;
    let mut line_count = 0usize;
    // `split_inclusive('\n')` yields the same lines as `str::lines` (once the
    // terminator, and a `\r` before it, are stripped) while tracking byte
    // offsets, so chunks slice the shared source instead of joining copies.
    for (i, piece) in source.split_inclusive('\n').enumerate() {
        line_count = i + 1;
        let line = piece.strip_suffix('\n').unwrap_or(piece);
        let line = line.strip_suffix('\r').unwrap_or(line);
        if let Some(sym) = block_symbol(line) {
            if i > start {
                flush_chunk(chunks, file, source, start, i, start_byte..offset, &symbol);
                start = i;
                start_byte = offset;
            }
            symbol = sym;
        } else if i - start >= MAX_CHUNK_LINES {
            flush_chunk(chunks, file, source, start, i, start_byte..offset, &symbol);
            start = i;
            start_byte = offset;
        }
        offset += piece.len();
    }
    flush_chunk(
        chunks,
        file,
        source,
        start,
        line_count,
        start_byte..source.len(),
        &symbol,
    );
}

fn chunk_file(file: &str, text: &str) -> Vec<CodeChunk> {
    let mut chunks = Vec::new();
    chunk_into(&Rc::from(file), &Rc::new(text.to_string()), &mut chunks);
    chunks
}

fn collect(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let name_os = e.file_name();
        // Borrowed when the name is valid UTF-8 (the usual case): no alloc.
        let name = name_os.to_string_lossy();
        // `file_type` comes from the directory entry itself; `path().is_dir()`
        // would stat every entry. Only symlinks need the stat, to keep
        // following them exactly as before.
        let is_dir = match e.file_type() {
            Ok(ft) if ft.is_dir() => true,
            Ok(ft) if !ft.is_symlink() => false,
            _ => e.path().is_dir(),
        };
        if is_dir {
            // Prune before allocating the path: target/.git/etc. subtrees
            // are never descended into.
            if !SKIP_DIRS.contains(&name.as_ref()) && !name.starts_with('.') {
                collect(&e.path(), out);
            }
        } else if Path::new(name.as_ref())
            .extension()
            .and_then(|s| s.to_str())
            .map_or(false, |x| EXTS.contains(&x))
        {
            out.push(e.path());
        }
    }
}

/// Index `root`, returning the chunks and how many files produced any.
fn index_dir(root: &Path) -> (Vec<CodeChunk>, usize) {
    let mut paths = Vec::new();
    if root.is_file() {
        paths.push(root.to_path_buf());
    } else {
        collect(root, &mut paths);
    }
    paths.sort_unstable();
    let mut chunks = Vec::new();
    let mut files = 0usize;
    for p in paths {
        let Ok(mut f) = fs::File::open(&p) else {
            continue;
        };
        let Ok(meta) = f.metadata() else {
            continue;
        };
        if meta.len() > MAX_FILE_BYTES {
            continue; // skip generated/minified monsters without reading them
        }
        let mut text = String::with_capacity(meta.len() as usize + 1);
        if f.read_to_string(&mut text).is_err() || text.len() as u64 > MAX_FILE_BYTES {
            continue;
        }
        let rel: Rc<str> = Rc::from(
            p.strip_prefix(root)
                .unwrap_or(&p)
                .to_string_lossy()
                .into_owned()
                .into_boxed_str(),
        );
        let before = chunks.len();
        chunk_into(&rel, &Rc::new(text), &mut chunks);
        if chunks.len() > before {
            files += 1;
        }
    }
    (chunks, files)
}

struct Index {
    chunks: Vec<CodeChunk>,
    /// Document frequency per term. IDF is derived from this per query term
    /// at search time, so no second vocabulary-sized map is built.
    df: FastMap<String, usize>,
    n: f64,
}

impl Index {
    fn build(chunks: Vec<CodeChunk>) -> Self {
        let n = chunks.len().max(1) as f64;
        let mut df: FastMap<String, usize> = FastMap::default();
        let bump = |df: &mut FastMap<String, usize>, t: &str| match df.get_mut(t) {
            Some(d) => *d += 1,
            None => {
                df.insert(t.to_string(), 1);
            }
        };
        for c in &chunks {
            // Term-count keys are already unique per chunk, so document
            // frequency needs no cloned HashSet of every term occurrence.
            for t in c.term_counts.keys() {
                bump(&mut df, t);
            }
            // Symbol terms count extra: searching a name should find its def.
            // Skip ones already counted via the body, and duplicates within
            // the symbol itself, so each term counts once per chunk.
            for (i, t) in c.symbol_terms.iter().enumerate() {
                if !c.term_counts.contains_key(t.as_str())
                    && !c.symbol_terms[..i].contains(t)
                {
                    bump(&mut df, t);
                }
            }
        }
        Self { chunks, df, n }
    }

    #[cfg(test)]
    fn search(&self, query: &str, k: usize) -> Vec<(f64, &CodeChunk)> {
        self.search_terms(&terms_of(query), k)
    }

    fn search_terms(&self, qterms: &[String], k: usize) -> Vec<(f64, &CodeChunk)> {
        if k == 0 {
            return Vec::new();
        }
        // IDF once per query term, not once per chunk per term.
        let query: Vec<(&str, f64)> = qterms
            .iter()
            .map(|q| {
                let idf = self
                    .df
                    .get(q.as_str())
                    .map_or(0.0, |d| ((self.n + 1.0) / (*d as f64 + 1.0)).ln() + 1.0);
                (q.as_str(), idf)
            })
            .collect();
        let mut scored: Vec<(f64, &CodeChunk, usize)> = Vec::new();
        for (idx, c) in self.chunks.iter().enumerate() {
            let mut score = 0.0;
            for &(q, idf) in &query {
                if idf == 0.0 {
                    continue;
                }
                // Look up only the query terms in the precomputed counts,
                // instead of rebuilding a TF map of the whole chunk.
                let count = c.term_counts.get(q).copied().unwrap_or(0);
                if count > 0 {
                    // log-tf so a word repeated 50x doesn't swamp relevance
                    score += (1.0 + count as f64).ln() * idf;
                }
                if c.symbol_terms.iter().any(|s| s == q) {
                    score += 2.0 * idf; // definition-site bonus
                }
            }
            if score > 0.0 {
                // Normalise a little by chunk size.
                scored.push((score / c.norm, c, idx));
            }
        }
        // Index tie-break reproduces the old stable-sort order exactly,
        // which lets selection + unstable sort replace a full stable sort.
        let by_rank = |a: &(f64, &CodeChunk, usize), b: &(f64, &CodeChunk, usize)| {
            b.0.total_cmp(&a.0).then_with(|| a.2.cmp(&b.2))
        };
        if scored.len() > k {
            scored.select_nth_unstable_by(k - 1, by_rank);
            scored.truncate(k);
        }
        scored.sort_unstable_by(by_rank);
        scored.into_iter().map(|(s, c, _)| (s, c)).collect()
    }
}

#[cfg(test)]
fn snippet(chunk: &CodeChunk, query: &str, max_lines: usize) -> String {
    snippet_terms(chunk, &terms_of(query), max_lines)
}

fn snippet_terms(chunk: &CodeChunk, qterms: &[String], max_lines: usize) -> String {
    // Centre the snippet on the first line mentioning a query term. Terms
    // are scanned in place; nothing is allocated per line.
    let centre = chunk
        .text()
        .lines()
        .position(|l| {
            let mut found = false;
            for_each_term(l, |t| {
                found = qterms.iter().any(|q| q == t);
                !found
            });
            found
        })
        .unwrap_or(0);
    let from = centre.saturating_sub(1);
    let mut out = String::new();
    for (i, l) in chunk.text().lines().skip(from).take(max_lines).enumerate() {
        if i > 0 {
            out.push('\n');
        }
        let _ = write!(out, "  {:>4} | {}", chunk.start_line + from + i, l.trim_end());
    }
    out
}

fn sample_chunks() -> Vec<CodeChunk> {
    let src = "fn parse_config(path: &str) -> Config {\n    // read file, split key=value lines\n}\n\nfn render_page(title: &str) -> String {\n    format!(\"<h1>{title}</h1>\")\n}\n";
    chunk_file("sample.rs", src)
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("Usage: rag-codebase [dir] <query words...>\nNo dir -> current directory. No query -> demo query.");
        return;
    }
    // Default scope is the current directory (`.`), never the parent:
    // `cargo run` in this project indexes this project only. Indexing a
    // parent tree happens only when the caller explicitly passes it or
    // runs from there, which is the documented behaviour for a search tool.
    let (root, query) = if !args.is_empty() && Path::new(&args[0]).exists() {
        (
            PathBuf::from(&args[0]),
            if args.len() > 1 {
                args[1..].join(" ")
            } else {
                "split identifier".into()
            },
        )
    } else if args.is_empty() {
        (PathBuf::from("."), "split identifier terms".into())
    } else {
        (PathBuf::from("."), args.join(" "))
    };

    let (mut chunks, mut files) = index_dir(&root);
    if chunks.is_empty() {
        println!("No source files under {}; using built-in sample.", root.display());
        chunks = sample_chunks();
        files = 1;
    }
    println!(
        "Indexed {} file(s), {} chunk(s) under {}. Query: {query}",
        files,
        chunks.len(),
        root.display()
    );
    let qterms = terms_of(&query);
    let index = Index::build(chunks);
    let hits = index.search_terms(&qterms, 5);
    if hits.is_empty() {
        println!("No matches. Try identifiers or keywords from the code.");
        return;
    }
    for (i, (score, c)) in hits.iter().enumerate() {
        println!(
            "\n{}. [{:.3}] {}:{}-{}  ({})",
            i + 1,
            score,
            c.file,
            c.start_line,
            c.end_line,
            c.symbol
        );
        println!("{}", snippet_terms(c, &qterms, 6));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_snake_and_camel_identifiers() {
        assert_eq!(split_identifier("parse_httpRequest"), vec!["parse", "http", "request"]);
        assert_eq!(split_identifier("HTTPServer"), vec!["http", "server"]);
    }

    #[test]
    fn split_identifier_edge_cases_unchanged() {
        // Acronym followed by digits: no boundary before `S` after `2`.
        assert_eq!(split_identifier("parseHTTP2Server"), vec!["parse", "http2server"]);
        // Single-letter pieces are dropped.
        assert_eq!(split_identifier("ABc"), vec!["bc"]);
        assert_eq!(split_identifier("x_y"), Vec::<String>::new());
        assert_eq!(split_identifier("xy_z"), vec!["xy"]);
        assert_eq!(terms_of("  split   identifier-terms "), vec!["split", "identifier", "terms"]);
    }

    #[test]
    fn chunks_on_function_boundaries_with_line_numbers() {
        let src = "use std::fs;\n\nfn alpha() {\n    1\n}\n\nfn beta() {\n    2\n}\n";
        let chunks = chunk_file("x.rs", src);
        let syms: Vec<&str> = chunks.iter().map(|c| c.symbol.as_str()).collect();
        assert!(syms.contains(&"alpha") && syms.contains(&"beta"));
        let beta = chunks.iter().find(|c| c.symbol == "beta").unwrap();
        assert_eq!(beta.start_line, 7);
        assert!(beta.text().contains("fn beta()"));
    }

    #[test]
    fn search_finds_definition_site_first() {
        let chunks = sample_chunks();
        let idx = Index::build(chunks);
        let hits = idx.search("parse config file", 3);
        assert_eq!(hits[0].1.symbol, "parse_config");
        assert!(snippet(hits[0].1, "config", 3).contains("parse_config"));
    }
}
