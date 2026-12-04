# Held-out drag comparison

Base commit `unavailable in this checkout`

Python source SHA-256 `a1661af6ca7b7811a1292f67c3e6b9d9d5afb1ca48941702f8bd7d9c806eebcb`

`/home/aether/aerodeck-venv/bin/python -m aerodeck.surrogate.drag_report --data data/bulk1 --device cuda --checkpoint data/bulk1/production.pt --checkpoint data/bulk1/production-drag.pt --output /home/aether/aerodeck-prod-reports-v2/drag_report.md`

Static metrics use the Section 6.2 neutral-control, zero-sideslip, attached-flow polar over all O3 speed knots. Control ΔCD RMSE is relative to the truth neutral drag at each attached-flow knot and uses present channels at nonzero deflections.

## data/bulk1/production.pt

### test_random (7,349 designs)

| Metric | Median | P95 | Designs |
|---|---:|---:|---:|
| Truth CD at truth min-CD knot | 0.015762 | 0.037294 | 7,349 |
| Predicted CD at truth min-CD knot | 0.047193 | 0.078662 | 7,349 |
| Truth CD at truth max-L/D knot | 0.028442 | 0.061733 | 7,349 |
| Predicted CD at truth max-L/D knot | 0.061248 | 0.10714 | 7,349 |
| Truth max L/D | 18.702 | 24.08 | 7,349 |
| Predicted max L/D | 13.722 | 17.256 | 7,349 |
| Signed max L/D error | -4.7098 | -1.869 | 7,349 |
| Absolute max L/D error | 4.7098 | 8.7781 | 7,349 |
| Relative ΔCD RMSE | 0.34342 | 1.1192 | 7,333 |

Nonpositive total CD at single-control knots (truth / prediction / evaluated) is 0 / 13,647 / 14,077,224.
Neutral-point absolute P95 is 25.714% MAC.

| Derived sign | Agreement | Matched / total |
|---|---:|---:|
| Cm_alpha | 98.381% | 21,690 / 22,047 |
| Cn_beta | 95.097% | 20,966 / 22,047 |
| Cl_beta | 97.963% | 21,598 / 22,047 |
| main_outboard_sym/CL power | 98.878% | 13,918 / 14,076 |
| main_outboard_sym/CD power | 92.363% | 13,001 / 14,076 |
| main_outboard_sym/Cm power | 96.164% | 13,536 / 14,076 |
| main_outboard_antisym/CL curvature | 85.575% | 15,840 / 18,510 |
| main_outboard_antisym/CD curvature | 87.915% | 16,273 / 18,510 |
| main_outboard_antisym/CY power | 97.758% | 18,095 / 18,510 |
| main_outboard_antisym/Cl power | 99.314% | 18,383 / 18,510 |
| main_outboard_antisym/Cm curvature | 79.200% | 14,660 / 18,510 |
| main_outboard_antisym/Cn power | 87.364% | 16,171 / 18,510 |
| second_sym/CL power | 91.378% | 11,541 / 12,630 |
| second_sym/CD power | 88.519% | 11,180 / 12,630 |
| second_sym/Cm power | 89.002% | 11,241 / 12,630 |
| second_antisym/CL curvature | 76.073% | 7,586 / 9,972 |
| second_antisym/CD curvature | 78.751% | 7,853 / 9,972 |
| second_antisym/CY power | 85.439% | 8,520 / 9,972 |
| second_antisym/Cl power | 82.090% | 8,186 / 9,972 |
| second_antisym/Cm curvature | 72.954% | 7,275 / 9,972 |
| second_antisym/Cn power | 84.136% | 8,390 / 9,972 |
| vertical/CL curvature | 29.703% | 3,805 / 12,810 |
| vertical/CD curvature | 95.207% | 12,196 / 12,810 |
| vertical/CY power | 99.641% | 12,764 / 12,810 |
| vertical/Cl power | 97.377% | 12,474 / 12,810 |
| vertical/Cm curvature | 86.846% | 11,125 / 12,810 |
| vertical/Cn power | 95.683% | 12,257 / 12,810 |
| main_inboard_sym/CL power | 99.918% | 15,782 / 15,795 |
| main_inboard_sym/CD power | 94.960% | 14,999 / 15,795 |
| main_inboard_sym/Cm power | 95.632% | 15,105 / 15,795 |

### test_canard (11,897 designs)

| Metric | Median | P95 | Designs |
|---|---:|---:|---:|
| Truth CD at truth min-CD knot | 0.017517 | 0.042096 | 11,897 |
| Predicted CD at truth min-CD knot | 0.047147 | 0.0765 | 11,897 |
| Truth CD at truth max-L/D knot | 0.032135 | 0.067023 | 11,897 |
| Predicted CD at truth max-L/D knot | 0.062839 | 0.1077 | 11,897 |
| Truth max L/D | 17.84 | 24.396 | 11,897 |
| Predicted max L/D | 13.642 | 17.441 | 11,897 |
| Signed max L/D error | -4.1017 | -1.4417 | 11,897 |
| Absolute max L/D error | 4.1026 | 8.2284 | 11,897 |
| Relative ΔCD RMSE | 0.44193 | 1.3535 | 11,892 |

Nonpositive total CD at single-control knots (truth / prediction / evaluated) is 0 / 76,441 / 24,410,232.
Neutral-point absolute P95 is 230.871% MAC.

| Derived sign | Agreement | Matched / total |
|---|---:|---:|
| Cm_alpha | 56.163% | 20,045 / 35,691 |
| Cn_beta | 72.248% | 25,786 / 35,691 |
| Cl_beta | 94.696% | 33,798 / 35,691 |
| main_outboard_sym/CL power | 98.167% | 19,864 / 20,235 |
| main_outboard_sym/CD power | 91.762% | 18,568 / 20,235 |
| main_outboard_sym/Cm power | 94.297% | 19,081 / 20,235 |
| main_outboard_antisym/CL curvature | 85.614% | 25,150 / 29,376 |
| main_outboard_antisym/CD curvature | 79.156% | 23,253 / 29,376 |
| main_outboard_antisym/CY power | 97.324% | 28,590 / 29,376 |
| main_outboard_antisym/Cl power | 99.033% | 29,092 / 29,376 |
| main_outboard_antisym/Cm curvature | 72.032% | 21,160 / 29,376 |
| main_outboard_antisym/Cn power | 90.257% | 26,514 / 29,376 |
| second_sym/CL power | 94.327% | 27,633 / 29,295 |
| second_sym/CD power | 82.082% | 24,046 / 29,295 |
| second_sym/Cm power | 88.309% | 25,870 / 29,295 |
| second_antisym/CL curvature | 70.469% | 14,308 / 20,304 |
| second_antisym/CD curvature | 72.124% | 14,644 / 20,304 |
| second_antisym/CY power | 82.462% | 16,743 / 20,304 |
| second_antisym/Cl power | 90.396% | 18,354 / 20,304 |
| second_antisym/Cm curvature | 34.107% | 6,925 / 20,304 |
| second_antisym/Cn power | 66.002% | 13,401 / 20,304 |
| vertical/CL curvature | 22.648% | 3,845 / 16,977 |
| vertical/CD curvature | 93.627% | 15,895 / 16,977 |
| vertical/CY power | 99.370% | 16,870 / 16,977 |
| vertical/Cl power | 97.449% | 16,544 / 16,977 |
| vertical/Cm curvature | 87.147% | 14,795 / 16,977 |
| vertical/Cn power | 81.015% | 13,754 / 16,977 |
| main_inboard_sym/CL power | 99.911% | 29,086 / 29,112 |
| main_inboard_sym/CD power | 94.174% | 27,416 / 29,112 |
| main_inboard_sym/Cm power | 96.307% | 28,037 / 29,112 |

### test_corner (5,402 designs)

| Metric | Median | P95 | Designs |
|---|---:|---:|---:|
| Truth CD at truth min-CD knot | 0.017902 | 0.0351 | 5,402 |
| Predicted CD at truth min-CD knot | 0.04827 | 0.072869 | 5,402 |
| Truth CD at truth max-L/D knot | 0.030672 | 0.058521 | 5,402 |
| Predicted CD at truth max-L/D knot | 0.064778 | 0.10735 | 5,402 |
| Truth max L/D | 22.216 | 30.082 | 5,402 |
| Predicted max L/D | 16.068 | 20.916 | 5,402 |
| Signed max L/D error | -6.0772 | -2.5516 | 5,402 |
| Absolute max L/D error | 6.0772 | 11.129 | 5,402 |
| Relative ΔCD RMSE | 0.48836 | 1.1782 | 5,386 |

Nonpositive total CD at single-control knots (truth / prediction / evaluated) is 0 / 22,969 / 10,478,160.
Neutral-point absolute P95 is 38.298% MAC.

| Derived sign | Agreement | Matched / total |
|---|---:|---:|
| Cm_alpha | 98.352% | 15,939 / 16,206 |
| Cn_beta | 94.533% | 15,320 / 16,206 |
| Cl_beta | 97.550% | 15,809 / 16,206 |
| main_outboard_sym/CL power | 98.180% | 12,085 / 12,309 |
| main_outboard_sym/CD power | 88.764% | 10,926 / 12,309 |
| main_outboard_sym/Cm power | 96.580% | 11,888 / 12,309 |
| main_outboard_antisym/CL curvature | 82.964% | 10,232 / 12,333 |
| main_outboard_antisym/CD curvature | 86.021% | 10,609 / 12,333 |
| main_outboard_antisym/CY power | 96.011% | 11,841 / 12,333 |
| main_outboard_antisym/Cl power | 98.881% | 12,195 / 12,333 |
| main_outboard_antisym/Cm curvature | 76.162% | 9,393 / 12,333 |
| main_outboard_antisym/Cn power | 91.105% | 11,236 / 12,333 |
| second_sym/CL power | 86.159% | 7,744 / 8,988 |
| second_sym/CD power | 78.104% | 7,020 / 8,988 |
| second_sym/Cm power | 88.574% | 7,961 / 8,988 |
| second_antisym/CL curvature | 73.033% | 6,527 / 8,937 |
| second_antisym/CD curvature | 73.503% | 6,569 / 8,937 |
| second_antisym/CY power | 81.012% | 7,240 / 8,937 |
| second_antisym/Cl power | 72.642% | 6,492 / 8,937 |
| second_antisym/Cm curvature | 73.447% | 6,564 / 8,937 |
| second_antisym/Cn power | 78.527% | 7,018 / 8,937 |
| vertical/CL curvature | 38.585% | 2,880 / 7,464 |
| vertical/CD curvature | 89.161% | 6,655 / 7,464 |
| vertical/CY power | 99.544% | 7,430 / 7,464 |
| vertical/Cl power | 93.730% | 6,996 / 7,464 |
| vertical/Cm curvature | 89.429% | 6,675 / 7,464 |
| vertical/Cn power | 95.204% | 7,106 / 7,464 |
| main_inboard_sym/CL power | 99.959% | 12,334 / 12,339 |
| main_inboard_sym/CD power | 92.293% | 11,388 / 12,339 |
| main_inboard_sym/Cm power | 97.155% | 11,988 / 12,339 |

## data/bulk1/production-drag.pt

### test_random (7,349 designs)

| Metric | Median | P95 | Designs |
|---|---:|---:|---:|
| Truth CD at truth min-CD knot | 0.015762 | 0.037294 | 7,349 |
| Predicted CD at truth min-CD knot | 0.017825 | 0.03914 | 7,349 |
| Truth CD at truth max-L/D knot | 0.028442 | 0.061733 | 7,349 |
| Predicted CD at truth max-L/D knot | 0.031153 | 0.067877 | 7,349 |
| Truth max L/D | 18.702 | 24.08 | 7,349 |
| Predicted max L/D | 18.268 | 23.456 | 7,349 |
| Signed max L/D error | -0.32655 | 0.71578 | 7,349 |
| Absolute max L/D error | 0.4358 | 1.7149 | 7,349 |
| Relative ΔCD RMSE | 0.22591 | 0.66151 | 7,333 |

Nonpositive total CD at single-control knots (truth / prediction / evaluated) is 0 / 0 / 14,077,224.
Neutral-point absolute P95 is 25.714% MAC.

| Derived sign | Agreement | Matched / total |
|---|---:|---:|
| Cm_alpha | 98.381% | 21,690 / 22,047 |
| Cn_beta | 95.097% | 20,966 / 22,047 |
| Cl_beta | 97.963% | 21,598 / 22,047 |
| main_outboard_sym/CL power | 98.878% | 13,918 / 14,076 |
| main_outboard_sym/CD power | 95.908% | 13,500 / 14,076 |
| main_outboard_sym/Cm power | 96.164% | 13,536 / 14,076 |
| main_outboard_antisym/CL curvature | 85.575% | 15,840 / 18,510 |
| main_outboard_antisym/CD curvature | 91.340% | 16,907 / 18,510 |
| main_outboard_antisym/CY power | 97.758% | 18,095 / 18,510 |
| main_outboard_antisym/Cl power | 99.314% | 18,383 / 18,510 |
| main_outboard_antisym/Cm curvature | 79.200% | 14,660 / 18,510 |
| main_outboard_antisym/Cn power | 87.364% | 16,171 / 18,510 |
| second_sym/CL power | 91.378% | 11,541 / 12,630 |
| second_sym/CD power | 91.845% | 11,600 / 12,630 |
| second_sym/Cm power | 89.002% | 11,241 / 12,630 |
| second_antisym/CL curvature | 76.073% | 7,586 / 9,972 |
| second_antisym/CD curvature | 84.376% | 8,414 / 9,972 |
| second_antisym/CY power | 85.439% | 8,520 / 9,972 |
| second_antisym/Cl power | 82.090% | 8,186 / 9,972 |
| second_antisym/Cm curvature | 72.954% | 7,275 / 9,972 |
| second_antisym/Cn power | 84.136% | 8,390 / 9,972 |
| vertical/CL curvature | 29.703% | 3,805 / 12,810 |
| vertical/CD curvature | 95.176% | 12,192 / 12,810 |
| vertical/CY power | 99.641% | 12,764 / 12,810 |
| vertical/Cl power | 97.377% | 12,474 / 12,810 |
| vertical/Cm curvature | 86.846% | 11,125 / 12,810 |
| vertical/Cn power | 95.683% | 12,257 / 12,810 |
| main_inboard_sym/CL power | 99.918% | 15,782 / 15,795 |
| main_inboard_sym/CD power | 96.923% | 15,309 / 15,795 |
| main_inboard_sym/Cm power | 95.632% | 15,105 / 15,795 |

### test_canard (11,897 designs)

| Metric | Median | P95 | Designs |
|---|---:|---:|---:|
| Truth CD at truth min-CD knot | 0.017517 | 0.042096 | 11,897 |
| Predicted CD at truth min-CD knot | 0.020268 | 0.043085 | 11,897 |
| Truth CD at truth max-L/D knot | 0.032135 | 0.067023 | 11,897 |
| Predicted CD at truth max-L/D knot | 0.033955 | 0.071874 | 11,897 |
| Truth max L/D | 17.84 | 24.396 | 11,897 |
| Predicted max L/D | 17.156 | 23.418 | 11,897 |
| Signed max L/D error | -0.65008 | 1.0186 | 11,897 |
| Absolute max L/D error | 0.75951 | 2.5126 | 11,897 |
| Relative ΔCD RMSE | 0.26541 | 0.94226 | 11,892 |

Nonpositive total CD at single-control knots (truth / prediction / evaluated) is 0 / 0 / 24,410,232.
Neutral-point absolute P95 is 230.871% MAC.

| Derived sign | Agreement | Matched / total |
|---|---:|---:|
| Cm_alpha | 56.163% | 20,045 / 35,691 |
| Cn_beta | 72.248% | 25,786 / 35,691 |
| Cl_beta | 94.696% | 33,798 / 35,691 |
| main_outboard_sym/CL power | 98.167% | 19,864 / 20,235 |
| main_outboard_sym/CD power | 94.569% | 19,136 / 20,235 |
| main_outboard_sym/Cm power | 94.297% | 19,081 / 20,235 |
| main_outboard_antisym/CL curvature | 85.614% | 25,150 / 29,376 |
| main_outboard_antisym/CD curvature | 85.175% | 25,021 / 29,376 |
| main_outboard_antisym/CY power | 97.324% | 28,590 / 29,376 |
| main_outboard_antisym/Cl power | 99.033% | 29,092 / 29,376 |
| main_outboard_antisym/Cm curvature | 72.032% | 21,160 / 29,376 |
| main_outboard_antisym/Cn power | 90.257% | 26,514 / 29,376 |
| second_sym/CL power | 94.327% | 27,633 / 29,295 |
| second_sym/CD power | 88.694% | 25,983 / 29,295 |
| second_sym/Cm power | 88.309% | 25,870 / 29,295 |
| second_antisym/CL curvature | 70.469% | 14,308 / 20,304 |
| second_antisym/CD curvature | 87.544% | 17,775 / 20,304 |
| second_antisym/CY power | 82.462% | 16,743 / 20,304 |
| second_antisym/Cl power | 90.396% | 18,354 / 20,304 |
| second_antisym/Cm curvature | 34.107% | 6,925 / 20,304 |
| second_antisym/Cn power | 66.002% | 13,401 / 20,304 |
| vertical/CL curvature | 22.648% | 3,845 / 16,977 |
| vertical/CD curvature | 94.328% | 16,014 / 16,977 |
| vertical/CY power | 99.370% | 16,870 / 16,977 |
| vertical/Cl power | 97.449% | 16,544 / 16,977 |
| vertical/Cm curvature | 87.147% | 14,795 / 16,977 |
| vertical/Cn power | 81.015% | 13,754 / 16,977 |
| main_inboard_sym/CL power | 99.911% | 29,086 / 29,112 |
| main_inboard_sym/CD power | 96.335% | 28,045 / 29,112 |
| main_inboard_sym/Cm power | 96.307% | 28,037 / 29,112 |

### test_corner (5,402 designs)

| Metric | Median | P95 | Designs |
|---|---:|---:|---:|
| Truth CD at truth min-CD knot | 0.017902 | 0.0351 | 5,402 |
| Predicted CD at truth min-CD knot | 0.018976 | 0.03703 | 5,402 |
| Truth CD at truth max-L/D knot | 0.030672 | 0.058521 | 5,402 |
| Predicted CD at truth max-L/D knot | 0.034191 | 0.066143 | 5,402 |
| Truth max L/D | 22.216 | 30.082 | 5,402 |
| Predicted max L/D | 21.68 | 29.13 | 5,402 |
| Signed max L/D error | -0.53278 | 1.0446 | 5,402 |
| Absolute max L/D error | 0.74052 | 2.3166 | 5,402 |
| Relative ΔCD RMSE | 0.3049 | 0.76416 | 5,386 |

Nonpositive total CD at single-control knots (truth / prediction / evaluated) is 0 / 0 / 10,478,160.
Neutral-point absolute P95 is 38.298% MAC.

| Derived sign | Agreement | Matched / total |
|---|---:|---:|
| Cm_alpha | 98.352% | 15,939 / 16,206 |
| Cn_beta | 94.533% | 15,320 / 16,206 |
| Cl_beta | 97.550% | 15,809 / 16,206 |
| main_outboard_sym/CL power | 98.180% | 12,085 / 12,309 |
| main_outboard_sym/CD power | 95.337% | 11,735 / 12,309 |
| main_outboard_sym/Cm power | 96.580% | 11,888 / 12,309 |
| main_outboard_antisym/CL curvature | 82.964% | 10,232 / 12,333 |
| main_outboard_antisym/CD curvature | 91.875% | 11,331 / 12,333 |
| main_outboard_antisym/CY power | 96.011% | 11,841 / 12,333 |
| main_outboard_antisym/Cl power | 98.881% | 12,195 / 12,333 |
| main_outboard_antisym/Cm curvature | 76.162% | 9,393 / 12,333 |
| main_outboard_antisym/Cn power | 91.105% | 11,236 / 12,333 |
| second_sym/CL power | 86.159% | 7,744 / 8,988 |
| second_sym/CD power | 85.926% | 7,723 / 8,988 |
| second_sym/Cm power | 88.574% | 7,961 / 8,988 |
| second_antisym/CL curvature | 73.033% | 6,527 / 8,937 |
| second_antisym/CD curvature | 81.302% | 7,266 / 8,937 |
| second_antisym/CY power | 81.012% | 7,240 / 8,937 |
| second_antisym/Cl power | 72.642% | 6,492 / 8,937 |
| second_antisym/Cm curvature | 73.447% | 6,564 / 8,937 |
| second_antisym/Cn power | 78.527% | 7,018 / 8,937 |
| vertical/CL curvature | 38.585% | 2,880 / 7,464 |
| vertical/CD curvature | 89.778% | 6,701 / 7,464 |
| vertical/CY power | 99.544% | 7,430 / 7,464 |
| vertical/Cl power | 93.730% | 6,996 / 7,464 |
| vertical/Cm curvature | 89.429% | 6,675 / 7,464 |
| vertical/Cn power | 95.204% | 7,106 / 7,464 |
| main_inboard_sym/CL power | 99.959% | 12,334 / 12,339 |
| main_inboard_sym/CD power | 95.956% | 11,840 / 12,339 |
| main_inboard_sym/Cm power | 97.155% | 11,988 / 12,339 |

