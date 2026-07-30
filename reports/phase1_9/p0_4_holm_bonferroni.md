# P0-4: Holm-Bonferroni correction across all 31 factorial effects

Corrected (prompt-level, paired-across-cells, P0-5) bootstrap, n_boot=5000. Two-sided bootstrap p-value per effect, Holm-Bonferroni step-down at family-wise alpha=0.05.

| rank | effect | point | p-value | Holm threshold | survives |
|---|---|---|---|---|---|
| 1 | mns | +0.00028 | <0.0002 | 0.00161 | True |
| 2 | bi | +0.00063 | <0.0002 | 0.00167 | True |
| 3 | head | -0.00508 | <0.0002 | 0.00172 | True |
| 4 | eager | +0.00021 | 0.02520 | 0.00179 | False |
| 5 | attn:head | +0.00010 | 0.03960 | 0.00185 | False |
| 6 | mns:bi | -0.00014 | 0.04400 | 0.00192 | False |
| 7 | attn | -0.00012 | 0.08440 | 0.00200 | False |
| 8 | eager:bi | +0.00014 | 0.09680 | 0.00208 | False |
| 9 | attn:mns:eager | -0.00008 | 0.20640 | 0.00217 | False |
| 10 | mns:eager:bi:head | +0.00005 | 0.21960 | 0.00227 | False |
| 11 | mns:eager:bi | +0.00007 | 0.22560 | 0.00238 | False |
| 12 | attn:mns:bi | +0.00009 | 0.23000 | 0.00250 | False |
| 13 | mns:eager | -0.00007 | 0.23480 | 0.00263 | False |
| 14 | attn:mns | -0.00008 | 0.24400 | 0.00278 | False |
| 15 | attn:eager:bi:head | -0.00005 | 0.29920 | 0.00294 | False |
| 16 | attn:eager:head | -0.00005 | 0.30680 | 0.00313 | False |
| 17 | attn:eager | +0.00007 | 0.33880 | 0.00333 | False |
| 18 | mns:head | -0.00004 | 0.38560 | 0.00357 | False |
| 19 | attn:mns:head | +0.00003 | 0.47520 | 0.00385 | False |
| 20 | attn:mns:eager:bi | +0.00004 | 0.51000 | 0.00417 | False |
| 21 | mns:bi:head | -0.00003 | 0.53920 | 0.00455 | False |
| 22 | attn:mns:bi:head | -0.00003 | 0.57880 | 0.00500 | False |
| 23 | bi:head | +0.00003 | 0.61600 | 0.00556 | False |
| 24 | attn:bi | +0.00004 | 0.61880 | 0.00625 | False |
| 25 | attn:mns:eager:head | +0.00002 | 0.66280 | 0.00714 | False |
| 26 | eager:bi:head | +0.00002 | 0.77240 | 0.00833 | False |
| 27 | attn:eager:bi | +0.00002 | 0.80240 | 0.01000 | False |
| 28 | eager:head | -0.00001 | 0.84560 | 0.01250 | False |
| 29 | attn:bi:head | -0.00001 | 0.86720 | 0.01667 | False |
| 30 | attn:mns:eager:bi:head | +0.00001 | 0.87280 | 0.02500 | False |
| 31 | mns:eager:head | -0.00000 | 0.97160 | 0.05000 | False |

**3 of 31 effects survive.**
