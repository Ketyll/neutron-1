# Issues and fixes

| Issue | Fix |
|---|---|
| `tokenizers` 1.0: `trainers` import fails | pin `tokenizers<1` |
| Wrong FineMath repository ID | `HuggingFaceTB/finemath` |
| pyarrow fails on large JSON documents (code dataset) | read `.json.gz` line by line |
| Embedding export shape mismatch | transpose the projection matrix |
| Parameter count was 18.9M too low (1,040,109,632) | add attention output gate and DeltaNet norm weights |
| `llama-server` not on PATH after winget | pass its full path to the script |
