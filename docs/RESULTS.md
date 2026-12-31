# Raw results (30 Dec 2026)

## Model self-tests (`py modele1b.py`)
```
couche linéaire 33,088,664 | couche attention 29,887,744 | embeddings 25,755,648
TOTAL 1,058,987,072
cache = passe complète : écart max 2.4e-07
blocs = récurrence : écart max 1.3e-15
surapprentissage : perte 5.37 -> 0.35
OK
```
Self-tests use a tiny model.

## Vocabulary study (tokens per 1,000 characters)
Train: web 700, Cosmopedia 500, FineMath 500, Python 300, Wikipedia 300 MB. Test: 30 MB per source.

| Source | 65K | 96K | 131K |
|---|---|---|---|
| code | 247.1 | 240.7 | 237.1 |
| cosmo | 183.4 | 180.7 | 179.4 |
| math | 293.5 | 290.3 | 288.5 |
| web | 212.6 | 208.7 | 206.6 |
| wiki | 241.3 | 235.3 | 231.9 |
| mean gain vs 65K | – | 1.90% | 2.92% |

## llama.cpp export (4-layer random model, F32, CPU)
```
écrit mini.gguf 922 Mo
tokenizer : 5/5 identiques
position 100 : écart max 0.0088 | même 1er token : True
position 101 : écart max 0.0072 | même 1er token : True
position 102 : écart max 0.0094 | même 1er token : True
position 103 : écart max 0.0036 | même 1er token : True
position 104 : écart max 0.0038 | même 1er token : True
position 105 : écart max 0.0036 | même 1er token : True
EXPORT OK
```
Values are maximum log-probability differences over llama.cpp's top 10.

## Not yet tested
Quantisation, 65K context, training speed, model quality.

## JAX / PyTorch parity (31 Dec 2026, `py test_jax.py`, CPU)
```
paramètres JAX : 1,058,987,072
mini : sortie, écart relatif 4.6e-06
mini : perte PyTorch 5.80761 | JAX 5.80761
mini : pire gradient 8.6e-06 (blocks.1.mixer.in_proj_b.weight)
largeur réelle : sortie, écart relatif 5.2e-06
PARITÉ OK
```
Mini model: outputs, loss and gradients. Full width (4 layers, vocabulary 1,000): outputs only.
Not tested: TPU, bf16 precision, multi-chip, throughput.
