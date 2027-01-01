# Issues and fixes

| Issue | Fix |
|---|---|
| `tokenizers` 1.0: `trainers` import fails | pin `tokenizers<1` |
| Wrong FineMath repository ID | `HuggingFaceTB/finemath` |
| pyarrow fails on large JSON documents (code dataset) | read `.json.gz` line by line |
| Embedding export shape mismatch | transpose the projection matrix |
| Parameter count was 18.9M too low (1,040,109,632) | add attention output gate and DeltaNet norm weights |
| `llama-server` not on PATH after winget | pass its full path to the script |

## 2027-01-01 - Data pipeline, first sample run
- Code source: 100% rejected as `autre_langage`. Cause: files are grouped by language and the first shuffled file was PHP (excluded). Fix: `code_stream` indexes the language of each file and mixes wanted languages (60% Python). Result: 44.7% kept.
- Manual audit (2-3 docs per source): Q&A pages in FineMath, ads/comment blocks in web STEM, LaTeX layout warnings in arXiv, OCR errors in books, low-value SEO text in FineMath.
- Added: Q&A page rejection, comment-block trimming, ad and LaTeX-warning line removal.
- Open: book OCR quality, low-value SEO text, larger audit (100 docs per source). No personal benchmarks in decontamination yet.
