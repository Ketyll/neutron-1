# Decision log

## 29 Dec 2026
- **Goal:** ≥1B parameters, English only, STEM, 65K context, small embeddings.
- **Hybrid 3:1:** fixed-size state in linear layers; exact recall from 8 attention layers.
- **32 × 1536:** depth for reasoning; 28 layers would fall below 1B.
- **Dense, no MoE:** less complexity and training risk.
- **Factorised embeddings:** fewer parameters; expanded at export.
- **Deferred:** sparse attention, gated residuals, n-gram embeddings.
- **Token budget:** to be set from measured compute.

## 30 Dec 2026
- **Vocabulary 65,536** (rule: 131K if mean gain ≥3%, else 96K if ≥2%).
- **Attention output gate** kept, following Qwen3.5.
- **Model named NEUTRON 1.**
- **TPU work postponed** pending compute availability.

## 2027-01-01 - Code mix: 45% Python (was 60%)
- Estimated unique Python tokens after filtering: ~3.7B; 60% of the 7.5B code target would need 4.5B.
- All code languages: ~16.7B available; arXiv ~6.0B (target 3.5B); books ~9.0B (target 1.5B). Estimates extrapolated from the 50 MB sample.
