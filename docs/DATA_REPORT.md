# Data filtering report (sample)

| Source | Docs read | Kept | Tokens kept | Tokens/doc | Rejections |
|---|---|---|---|---|---|
| math_nemotron | 13227 | 98.4% | 14.3M | 1101 | lignes_repetees 0.9%, caracteres 0.3%, repetitif 0.2%, benchmark 0.2%, latex_casse 0.1%, forum_ou_pub 0.0% |
| math_finemath | 9732 | 92.1% | 13.0M | 1454 | lignes_repetees 3.6%, caracteres 1.9%, repetitif 0.8%, forum_ou_pub 0.7%, latex_casse 0.6%, trop_court 0.3%, benchmark 0.1% |
| code | 10803 | 44.7% | 5.3M | 1091 | score_faible 51.6%, caracteres 2.9%, trop_court 0.7%, repetitif 0.1%, benchmark 0.0% |
| arxiv | 751 | 98.9% | 15.1M | 20384 | pas_anglais 0.7%, lignes_repetees 0.4% |
| books | 151 | 94.7% | 9.5M | 66266 | benchmark 3.3%, trop_court 1.3%, trop_long 0.7% |
| wiki | 19962 | 82.8% | 11.3M | 685 | trop_court 8.9%, caracteres 3.7%, pas_anglais 3.4%, quasi_doublon 1.2%, lignes_repetees 0.0%, repetitif 0.0%, benchmark 0.0% |
| cosmo | 13367 | 99.7% | 9.1M | 686 | caracteres 0.2%, trop_court 0.1%, lignes_repetees 0.0%, pas_anglais 0.0%, benchmark 0.0%, doublon_exact 0.0% |
| web_stem | 4536 | 66.3% | 8.8M | 2926 | forum_ou_pub 16.5%, menus 6.4%, caracteres 5.1%, pas_anglais 4.9%, lignes_repetees 0.6%, repetitif 0.3% |
