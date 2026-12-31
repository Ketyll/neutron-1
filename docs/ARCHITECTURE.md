# Architecture

| Item | Value |
|---|---|
| Layers / hidden size | 32 / 1536 |
| Pattern | full attention at layers 4, 8, …, 32; Gated DeltaNet elsewhere |
| Gated DeltaNet | 12 heads × 128, depthwise conv kernel 4 |
| Attention | 12 query heads, 4 KV heads, size 128, output gate, QK-norm |
| Feed-forward | SwiGLU 4608 |
| Positions | RoPE on 25% of each head, theta 1e6 |
| Normalisation | zero-centred RMSNorm, pre-norm |
| Embeddings | 65,536 × 384 × 1536, tied with output; dense at export |

## Parameters
| Part | Total |
|---|---|
| 24 DeltaNet blocks (33,088,664 each) | 794,127,936 |
| 8 attention blocks (29,887,744 each) | 239,101,952 |
| Embeddings | 25,755,648 |
| Final norm | 1,536 |
| **Total** | **1,058,987,072** |

## Memory at 65,536 tokens (computed, not measured)
8-bit KV cache: 512 MiB before format overhead. FP32 recurrent state: about 19 MB.
