# NEUTRON 1 (KETYLL)

A from-scratch, English-only, STEM-focused language model of about 1.06B parameters.

**Status (30 Dec 2026): architecture, tokenizer study and llama.cpp export validated. Not trained yet.**

- 32 layers × 1536: 8 × (3 Gated DeltaNet + 1 full attention), Qwen3.5-style
- 1,058,987,072 parameters; 65,536-token vocabulary; 65,536-token context (target, untested)
- Planned: 4-bit weights, 8-bit KV cache

| File | Purpose |
|---|---|
| `modele1b.py` | PyTorch model and self-tests (`py modele1b.py`) |
| `tok_test.py` | Vocabulary size study (`data`, `train`, `eval`); edit `ROOT` for your paths |
| `export_gguf.py` | Random-weight mini model to GGUF, compared with llama.cpp |
| `neutron_jax.py` | JAX model, same parameter names as PyTorch |
| `test_jax.py` | PyTorch / JAX parity test |
| `docs/` | Architecture, decisions, results, issues, run template |

Requirements: `torch`, `jax`, `tokenizers<1`, `datasets`, `ftfy`, `gguf`, llama.cpp.
