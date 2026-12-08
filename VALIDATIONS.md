# Validations

Este documento resume que valida `experiments/atracctor/Dememte_e5y.ipynb` frente al notebook ganador `experiments/atracctor/e5_final_clean.ipynb`.

El punto de partida correcto es:

- `e5_final_clean.ipynb`: conserva el checkpoint ganador historico `E5 combined dropout + OOD tau 1.50`.
- `Dememte_e5y.ipynb`: toma esa arquitectura E5 y agrega validaciones criticas: multi-seed, ablaciones, split oficial secundario, calibracion, OOD, pruebas pareadas, bootstrap y artefactos de reporte.

Artefactos principales:

- `experiments/VQ/out/artifacts/dememte_attractor_memory_20260511_115053/attractor_memory_results.csv`
- `experiments/VQ/out/artifacts/dememte_attractor_memory_20260511_115053/attractor_signal_curves.csv`
- `experiments/atracctor/out/artifacts/dememte_e5_critical/critical_summary.csv`
- `experiments/atracctor/out/artifacts/dememte_e5_critical/critical_seed_metrics.csv`
- `experiments/atracctor/out/artifacts/dememte_e5_critical/critical_mcnemar.csv`
- `experiments/atracctor/out/artifacts/dememte_e5_critical/critical_bootstrap_ci.csv`
- `experiments/atracctor/out/artifacts/dememte_e5_critical/critical_ood_scores.csv`
- `experiments/atracctor/out/artifacts/dememte_e5_critical/official_split_secondary.csv`

## Que Evalua `Dememte_e5y.ipynb`

| Bloque | Evaluacion anadida | Resultado/artefacto |
|---|---|---|
| Checkpoint ganador | Carga `e5_combined_dropout_ood_tau_150_best.pt` y ejecuta sanity check de shapes, gate, prior, raw gate, sigreg, denoise y VQ | Validado antes del protocolo critico |
| Corrupciones estrictas | `gaussian_noise` 0.5/1.0/1.5, `pixel_mask` 0.25/0.5/0.75, `cutout` 0.2/0.35/0.5, `blur` 0.35/0.6/0.85 | `critical_signal_curves.csv`, `critical_seed_metrics.csv` |
| Multi-seed | Seeds 42, 43, 44, 45, 46 | `critical_summary.csv` promedia 5 corridas por variante |
| Ablaciones E5 | `no_ood`, `no_familiarity`, `no_antipareidolia`, `freeze_vq_phase3`, `partial_unfreeze_backbone`, `attractor_disabled` | 35 corridas: 7 variantes x 5 seeds |
| Calibracion | ECE, NLL, Brier | `critical_seed_metrics.csv`, `critical_summary.csv` |
| Clasificacion selectiva | AURC por confianza y por gate; coverage at 5% risk | `critical_seed_metrics.csv`, `critical_summary.csv` |
| OOD | AUROC/AUPR para `ood_risk`, `dq_norm`, `gate_entropy`, `mahalanobis`, `1_minus_familiarity` | `critical_ood_scores.csv` |
| Estadistica pareada | McNemar por seed contra E5 final | `critical_mcnemar.csv` |
| Incertidumbre de estimacion | Bootstrap CI, 1000 iteraciones por seed/variante | `critical_bootstrap_ci.csv` |
| Comparabilidad de dataset | Evaluacion secundaria con split oficial Flowers102 | `official_split_secondary.csv` |
| Reportabilidad | Model card y datasheet | `model_card_e5.json`, `datasheet_setting.json` |

## Comparacion Contra `e5_final_clean`

El checkpoint ganador de `e5_final_clean` es una corrida historica unica. `Dememte_e5y` reentrena la misma familia E5 bajo 5 seeds; por eso la comparacion debe leerse como estabilidad del diseno, no como reemplazo directo del checkpoint ganador.

| Metrica | `e5_final_clean` ganador | `Dememte_e5y` E5, media 5 seeds | Delta |
|---|---:|---:|---:|
| Clean acc | 0.7653 | 0.7685 +/- 0.0255 | +0.0032 |
| Corrupt acc avg | 0.4313 | 0.4116 +/- 0.0174 | -0.0197 |
| Gaussian noise | 0.2471 | 0.1808 +/- 0.0129 | -0.0664 |
| Pixel mask | 0.1628 | 0.1164 +/- 0.0166 | -0.0464 |
| Cutout | 0.6570 | 0.6723 +/- 0.0201 | +0.0153 |
| Blur | 0.6584 | 0.6770 +/- 0.0292 | +0.0186 |
| Gate mean clean | 0.2005 | 0.1544 +/- 0.0423 | -0.0461 |
| Gate mean blur | 0.2104 | 0.1547 +/- 0.0400 | -0.0557 |
| Gate mean cutout | 0.1976 | 0.1433 +/- 0.0384 | -0.0543 |
| Gate mean gaussian heavy | 0.0887 | 0.0432 +/- 0.0383 | -0.0455 |
| Gate order margin | 0.1089 | 0.1001 +/- 0.0474 | -0.0088 |
| Gate order success | True | 1.0 +/- 0.0 | estable |
| Pareto strict success | True | 0.8 +/- 0.4472 | no siempre |
| Strict acceptance success | True | 0.4 +/- 0.5477 | mas debil |
| Harmful changes | 0.00590 | 0.00579 +/- 0.00081 | leve mejora |
| Pareidolia rate | 0.000257 | 0.000076 +/- 0.000170 | mejora |
| Gate entropy | 0.3893 | 0.3527 +/- 0.0411 | menor |

Lectura: el checkpoint ganador de `e5_final_clean` sigue siendo el resultado historico fuerte. El protocolo multi-seed muestra que el diseno E5 mantiene clean accuracy y mejora cutout/blur y pareidolia, pero no reproduce de forma estable la robustez del ganador en gaussian noise ni pixel mask.

## Resultados Por Seed Del E5 Final

| Seed | Clean acc | Corrupt avg | Gaussian | Pixel mask | Cutout | Blur | Strict acceptance | Pareto strict | Gate order |
|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| 42 | 0.7309 | 0.3832 | 0.1609 | 0.0912 | 0.6443 | 0.6365 | False | False | True |
| 43 | 0.7913 | 0.4221 | 0.1760 | 0.1261 | 0.6859 | 0.7003 | True | True | True |
| 44 | 0.7536 | 0.4076 | 0.1895 | 0.1179 | 0.6625 | 0.6605 | False | True | True |
| 45 | 0.7852 | 0.4272 | 0.1933 | 0.1351 | 0.6728 | 0.7076 | False | True | True |
| 46 | 0.7814 | 0.4178 | 0.1842 | 0.1115 | 0.6958 | 0.6798 | True | True | True |

## Ablaciones E5 En El Protocolo Nuevo

| Variante | Clean acc mean | Corrupt avg mean | Gaussian | Pixel mask | Cutout | Blur | Strict acceptance | Pareto strict | Gate order | Harmful changes | Pareidolia rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `partial_unfreeze_backbone` | 0.8329 | 0.4553 | 0.2002 | 0.1295 | 0.7369 | 0.7545 | 0.6 | 1.0 | 1.0 | 0.00582 | 0.000070 |
| `no_antipareidolia` | 0.7683 | 0.4183 | 0.1999 | 0.1235 | 0.6741 | 0.6756 | 0.8 | 0.8 | 1.0 | 0.00544 | 0.000130 |
| `no_ood` | 0.7748 | 0.4182 | 0.1906 | 0.1207 | 0.6813 | 0.6801 | 0.6 | 1.0 | 1.0 | 0.00563 | 0.000000 |
| `no_familiarity` | 0.7669 | 0.4149 | 0.2003 | 0.1267 | 0.6683 | 0.6643 | 0.0 | 0.0 | 0.0 | 0.00576 | 0.000000 |
| `attractor_disabled` | 0.7694 | 0.4136 | 0.1884 | 0.1130 | 0.6727 | 0.6805 | 0.2 | 0.2 | 0.2 | 0.00308 | 0.000000 |
| `e5_combined_dropout_ood_tau_150` | 0.7685 | 0.4116 | 0.1808 | 0.1164 | 0.6723 | 0.6770 | 0.4 | 0.8 | 1.0 | 0.00579 | 0.000076 |
| `freeze_vq_phase3` | 0.3149 | 0.1406 | 0.0589 | 0.0435 | 0.2247 | 0.2352 | 0.0 | 0.0 | 1.0 | 0.00843 | 0.000000 |

Lectura: `partial_unfreeze_backbone` es la variante mas fuerte en accuracy. Esto no invalida el checkpoint ganador E5, pero si indica que el reporte no debe presentar la ResNet18 congelada como techo suficiente sin comparar fine-tuning parcial.

## Calibracion, Seleccion Y OOD Del E5 Final

| Metrica | Media 5 seeds | Std |
|---|---:|---:|
| ECE clean | 0.3960 | 0.0326 |
| ECE corrupt avg | 0.2297 | 0.0114 |
| NLL clean | 1.4983 | 0.2033 |
| NLL corrupt avg | 2.8608 | 0.1439 |
| Brier clean | 0.5200 | 0.0592 |
| Brier corrupt avg | 0.7802 | 0.0282 |
| AURC confidence clean | 0.0650 | 0.0125 |
| AURC confidence corrupt avg | 0.4377 | 0.0158 |
| AURC gate clean | 0.2086 | 0.0270 |
| AURC gate corrupt avg | 0.5481 | 0.0259 |

### OOD Scores Del E5 Final

| Score | AUROC mean | AUROC std | AUPR mean | AUPR std |
|---|---:|---:|---:|---:|
| Mahalanobis | 0.8299 | 0.0080 | 0.9827 | 0.0010 |
| 1 - familiarity | 0.6191 | 0.0384 | 0.9432 | 0.0082 |
| Gate entropy | 0.3871 | 0.0354 | 0.8984 | 0.0061 |
| OOD risk | 0.3149 | 0.0297 | 0.8849 | 0.0052 |
| DQ norm | 0.3149 | 0.0297 | 0.8848 | 0.0050 |

Lectura: Mahalanobis es claramente mejor como detector OOD sintetico que las senales internas `ood_risk`/`dq_norm`. El gate sigue siendo util para el mecanismo interno, pero no debe venderse como el mejor detector OOD por si solo.

## Respuesta A La Tabla Comparativa De Arquitectura Y Modelado

| Decision | Opcion actual del report | Evidencia del protocolo `Dememte_e5y` | Respuesta para el report | Prioridad |
|---|---|---|---|---|
| Backbone | ResNet18 ImageNet congelada | La ablation `partial_unfreeze_backbone` sube de 0.7685 a 0.8329 en clean acc y de 0.4116 a 0.4553 en corrupt avg. Tambien alcanza Pareto strict 1.0 y gate order 1.0. | La limitacion queda confirmada. El report debe incluir congelado vs descongelado parcial y no presentar backbone congelado como decision cerrada. `partial_unfreeze_backbone` es el candidato mas fuerte para accuracy. | Alta |
| Memoria latente | VQ 2D con 1024 embeddings | `freeze_vq_phase3` colapsa: clean acc 0.3149 y corrupt avg 0.1406. Esto indica que la memoria/VQ entrenable en fase 3 es importante, pero el protocolo todavia no reporta perplexity, uso de codigos ni active codes. | La utilidad funcional del modulo queda apoyada indirectamente, pero falta evidencia diagnostica de codebook. Anadir perplexity/active codes y comparar sin VQ o con RQ-VAE sigue siendo necesario. | Alta |
| Atractor residual | Correccion token a token 128->512->128 | `attractor_disabled` mantiene clean/corrupt similares al E5 final: 0.7694/0.4136 vs 0.7685/0.4116, pero falla validaciones conceptuales: strict acceptance 0.2, Pareto strict 0.2 y gate order 0.2. | La ventaja del attractor no aparece como ganancia bruta de accuracy, sino como parte del comportamiento controlado del gate. El report debe evitar decir que el attractor mejora accuracy por si solo; debe defenderlo por control/validacion o simplificarlo. | Media |
| Gate interpretado | Prior x MLP con incertidumbre, familiaridad y OOD | E5 final logra gate order success 1.0, pero strict acceptance solo 0.4. `no_ood` y `no_antipareidolia` superan al E5 final en corrupt avg. En OOD, Mahalanobis AUROC 0.8299 supera mucho a `ood_risk` AUROC 0.3149. | El gate interpretado queda parcialmente validado como mecanismo de control, no como detector OOD suficiente. El report debe incorporar Mahalanobis/ensembles/calibracion como comparadores fuertes y matizar la interpretacion de `ood_risk`. | Alta |

## Conclusion Para El Report

El resultado ganador de `e5_final_clean.ipynb` sigue siendo el checkpoint historico que se debe citar como mejor E5 limpio. `Dememte_e5y.ipynb` no reemplaza ese resultado; lo audita.

La auditoria deja tres conclusiones:

1. E5 es estable en clean accuracy, gate order y pareidolia baja, pero la robustez a gaussian noise y pixel mask no se reproduce con la misma fuerza del checkpoint ganador.
2. La decision de backbone congelado queda debilitada: `partial_unfreeze_backbone` es superior en accuracy y debe entrar como comparacion principal.
3. El gate/attractor son defendibles como mecanismo de control e interpretacion, pero no como el mejor detector OOD ni como fuente aislada de mejora de accuracy.

Recomendacion de escritura: presentar `Dememte_e5y` como validacion critica del E5 ganador, no como una nueva version ganadora. El claim mas seguro es que E5 reduce pareidolia y organiza la respuesta del gate bajo corrupcion, mientras que la mejor ruta para accuracy requiere fine-tuning parcial del backbone y comparadores OOD externos.
