# Soft final insertion at the release code (M18)

Code 44a067e5b. Harness <development scripts>/spa044/soft; data file `records/data/soft-insertion-044.json`.
Score: mean map-model FSC over the set's band in the model's mask; the model docked once into the standard arm.

| Set | Particles | Band (A) | Standard | Repeat | Soft | Gain | Repeat diff. | Hand flipped | Card |
|---|---|---|---|---|---|---|---|---|---|
| beta-gal 4,452 | 4,452 | 3.5-2.8 | 0.5304 | 0.5305 | 0.5472 | +0.0168 | 0.0001 | False | NVIDIA RTX PRO 4500 Blackwell |
| T20S | 10,074 | 3.5-3 | 0.6219 | 0.6219 | 0.6399 | +0.0180 | 0.0000 | False | NVIDIA RTX PRO 4500 Blackwell |
| HCN1 | 39,352 | 4.5-3.6 | 0.6391 | 0.6391 | 0.6473 | +0.0082 | 0.0000 | False | NVIDIA RTX PRO 4500 Blackwell |
| CB1-Gi | 90,992 | 4.5-3.6 | 0.5912 | 0.5910 | 0.5956 | +0.0044 | 0.0002 | False | NVIDIA RTX PRO 4500 Blackwell |
| INX-6 | 100,631 | 4-3.3 | 0.4766 | 0.4767 | 0.4813 | +0.0047 | 0.0001 | False | NVIDIA RTX PRO 4500 Blackwell |
| beta-gal 153,345 (EMPIAR-10204) | 153,345 | 3-2.6 | 0.6145 | 0.6145 | 0.6398 | +0.0253 | 0.0000 | False | NVIDIA RTX PRO 4500 Blackwell |
| TRPV1 (EMPIAR-10059) | 310,977 | 3.5-2.8 | 0.5558 | 0.5558 | 0.5587 | +0.0029 | 0.0000 | True | NVIDIA RTX 4500 Ada Generation |
| GLP-1R (EMPIAR-10673) | 29,606 | 4-3.2 | 0.3882 | 0.3884 | 0.3938 | +0.0056 | 0.0002 | True | NVIDIA RTX PRO 4500 Blackwell |
| PfCRT (EMPIAR-10330) | 16,904 | 4.5-3.6 | 0.6437 | 0.6437 | 0.6476 | +0.0039 | 0.0000 | False | NVIDIA RTX PRO 4500 Blackwell |
| Pf80S (EMPIAR-10028) | 105,246 | 3.5-2.9 | 0.4780 | 0.4780 | 0.4802 | +0.0022 | 0.0000 | True | NVIDIA RTX PRO 4500 Blackwell |
| tri-snRNP (EMPIAR-10073) | 138,899 | 4.5-3.6 | 0.2806 | 0.2806 | 0.2898 | +0.0092 | 0.0000 | True | NVIDIA RTX 4500 Ada Generation |

| Simulated set | Standard | Soft final | Soft every iteration | Soft - standard |
|---|---|---|---|---|
| n1 | 0.9932 | 0.9933 | 0.988 | 0.0001 |
| n2 | 0.9834 | 0.9839 | 0.9775 | 0.0005 |
| n4 | 0.9386 | 0.9414 | 0.9298 | 0.0028 |
| n4c | 0.9823 | 0.9822 | 0.974 | -0.0001 |

Soft above the standard refinement and its repeat on 11 of 11 real sets; gain beyond the repeat difference on 11; gains [0.0022, 0.0253], repeat differences [0.0, 0.0002].
