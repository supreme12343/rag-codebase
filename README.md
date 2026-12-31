# 06-rag-codebase — offline codebase search

"Where is X handled?" without an API: source files are indexed recursively,
chunked on function/type boundaries, and ranked with TF-IDF over split
identifiers (`parse_httpRequest` → parse/http/request). Std-only Rust.

## Run

```sh
cargo run                                  # indexes this project, demo query
cargo run -- "split identifier"
cargo run -- ~/some/repo "config file parsing"
cargo test
```

Example output:

```
Indexed 2 file(s), 22 chunk(s) under ..
1. [7.094] src/main.rs:53-59  (terms_of)
     53 | fn terms_of(text: &str) -> Vec<String> {
2. [4.436] src/main.rs:26-52  (split_identifier)
     26 | fn split_identifier(word: &str) -> Vec<String> {
```

## Design

- **Walk**: recursive; skips `target/`, `.git/`, `node_modules/`, dot-dirs,
  files >512 KB. Extensions: rs/py/js/ts/go/java/c/cpp/rb/md.
- **Chunking heuristics**: a new chunk starts at `fn`/`def`/`function`/
  `class`/`struct`/`impl`/arrow-functions/Markdown headings; 60-line cap so
  giant functions stay retrievable. Each chunk keeps file + line range +
  symbol name.
- **Ranking**: log-TF × IDF, length-normalised, with a definition-site bonus
  when the query matches the chunk's symbol — searching a name finds its
  definition first, not its callers.
- **Snippets**: centred on the first line mentioning a query term, with
  real line numbers.

## Plug in a real LLM / embeddings later

- Embed each chunk (code embedding model) and hybrid-rank with TF-IDF.
- Feed top chunks to an LLM for "explain / where do I change X" answers,
  citing `file:line` from the chunk metadata.
- Swap heuristics for tree-sitter AST chunking for exact symbol boundaries.

## License

AGPL-3.0-only. See [../LICENSE](../LICENSE).

## UI

Agent Console (Raylight design, same for all 20 tools): `cargo run --bin ui -- 7878`, then open http://127.0.0.1:7878 — see [UI.md](UI.md).
