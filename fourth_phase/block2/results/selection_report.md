# Vaccination Step 1: Smarter Selection (no retraining)

Same scores as Block 2, turned into a vaccination list in three ways: **top-k** (Block 2), **discount** (pick one at a time, then down-weight each contact j of the vaccinated person v by 1 - c_jv / C_j), and **adaptive** (vaccinate 2.5% at a time and recompute the scores on the remaining network). Both rules are applied to our model and to Strength. Outbreak reduction = 1 - outbreak with / without vaccination (200 live-edge samples, calibrated regime, same random samples for every plan). Higher is better; best plan per row in **bold**. Random and True SIR ranking are references.

## Mean outbreak reduction over 26 networks

| % vaccinated | Ours: top-k | Ours + discount | Ours + adaptive | Strength: top-k | Strength + discount | Strength + adaptive | Random | True SIR ranking |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.5% | 0.337 | **0.386** | 0.337 | 0.334 | 0.365 | 0.334 | 0.111 | 0.350 |
| 5.0% | 0.513 | **0.588** | 0.566 | 0.548 | 0.562 | 0.561 | 0.216 | 0.521 |
| 10.0% | 0.670 | **0.754** | 0.750 | 0.724 | 0.741 | 0.749 | 0.380 | 0.675 |
| 15.0% | 0.770 | 0.819 | **0.827** | 0.800 | 0.818 | 0.827 | 0.501 | 0.756 |
| 20.0% | 0.817 | 0.857 | 0.864 | 0.840 | 0.856 | **0.864** | 0.595 | 0.799 |

## Mean peak reduction over 26 networks

| % vaccinated | Ours: top-k | Ours + discount | Ours + adaptive | Strength: top-k | Strength + discount | Strength + adaptive | Random | True SIR ranking |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.5% | 0.261 | **0.301** | 0.261 | 0.259 | 0.286 | 0.259 | 0.076 | 0.270 |
| 5.0% | 0.393 | **0.447** | 0.432 | 0.419 | 0.429 | 0.430 | 0.158 | 0.394 |
| 10.0% | 0.514 | 0.579 | **0.580** | 0.558 | 0.569 | 0.578 | 0.270 | 0.512 |
| 15.0% | 0.594 | 0.639 | **0.646** | 0.623 | 0.637 | 0.646 | 0.366 | 0.580 |
| 20.0% | 0.634 | 0.676 | 0.681 | 0.658 | 0.677 | **0.682** | 0.440 | 0.620 |

## Outbreak reduction per network, 5% vaccinated

| Dataset | Group | Ours: top-k | Ours + discount | Ours + adaptive | Strength: top-k | Strength + discount | Strength + adaptive | Random | True SIR ranking |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LH10_Hospital | Face-to-face | 0.602 | 0.611 | **0.643** | 0.602 | 0.589 | **0.643** | 0.169 | 0.602 |
| LyonSchool_Primary | Face-to-face | 0.504 | 0.609 | 0.585 | 0.590 | 0.594 | **0.609** | 0.228 | 0.509 |
| Thiers11_HighSchool | Face-to-face | 0.523 | 0.546 | **0.553** | 0.373 | 0.412 | 0.373 | 0.194 | 0.497 |
| Thiers12_HighSchool | Face-to-face | 0.518 | **0.660** | 0.579 | 0.591 | 0.630 | 0.625 | 0.198 | 0.536 |
| Thiers13_HighSchool | Face-to-face | 0.492 | **0.640** | 0.584 | 0.496 | 0.541 | 0.571 | 0.261 | 0.491 |
| InVS13_Workplace | Face-to-face | 0.529 | 0.526 | 0.526 | 0.502 | **0.591** | 0.502 | 0.148 | 0.440 |
| InVS15_Workplace | Face-to-face | 0.617 | 0.667 | 0.656 | 0.670 | 0.670 | **0.673** | 0.248 | 0.589 |
| SFHH_Conference | Face-to-face | 0.831 | 0.809 | 0.848 | 0.838 | 0.766 | **0.857** | 0.199 | 0.850 |
| HT09_Conference | Face-to-face | 0.633 | **0.639** | 0.620 | 0.563 | 0.565 | 0.539 | 0.196 | 0.623 |
| Infectious_Museum | Face-to-face | 0.554 | **0.726** | 0.654 | 0.583 | 0.567 | 0.567 | 0.222 | 0.556 |
| Malawi_Village | Face-to-face | 0.225 | 0.394 | **0.415** | 0.279 | 0.271 | 0.291 | 0.121 | 0.225 |
| Kenya_Households | Face-to-face | 0.338 | **0.407** | **0.407** | 0.338 | 0.335 | 0.335 | 0.103 | 0.322 |
| Utah_MiddleSchool | Proximity | 0.624 | 0.673 | 0.668 | 0.671 | **0.676** | 0.676 | 0.346 | 0.636 |
| Utah_ElementarySchool | Proximity | 0.314 | 0.559 | 0.352 | 0.491 | **0.572** | 0.491 | 0.309 | 0.414 |
| Utah_MiddleSchool_1m | Proximity | 0.618 | 0.724 | 0.682 | 0.728 | 0.732 | **0.733** | 0.351 | 0.623 |
| Utah_ElementarySchool_1m | Proximity | 0.335 | 0.550 | 0.392 | 0.469 | **0.565** | 0.473 | 0.280 | 0.329 |
| Copenhagen_BT | Proximity | 0.799 | **0.840** | 0.827 | 0.832 | 0.822 | 0.830 | 0.282 | 0.806 |
| RealityMining_BT | Proximity | 0.553 | 0.559 | 0.581 | **0.601** | 0.551 | **0.601** | 0.146 | 0.553 |
| Haggle_Infocom05 | Proximity | **0.473** | 0.424 | 0.463 | 0.429 | 0.422 | 0.440 | 0.082 | 0.425 |
| LH10_Hospital_Coloc | Co-location | 0.343 | **0.457** | 0.427 | 0.343 | 0.423 | 0.375 | 0.165 | 0.444 |
| InVS13_Workplace_Coloc | Co-location | 0.500 | 0.540 | 0.541 | 0.535 | 0.517 | **0.551** | 0.182 | 0.535 |
| InVS15_Workplace_Coloc | Co-location | 0.571 | **0.617** | 0.598 | 0.599 | 0.609 | 0.608 | 0.255 | 0.549 |
| SFHH_Conference_Coloc | Co-location | 0.821 | 0.803 | **0.826** | 0.823 | 0.800 | **0.826** | 0.238 | 0.825 |
| LyonSchool_Primary_Coloc | Co-location | 0.513 | 0.529 | **0.533** | 0.532 | 0.530 | 0.531 | 0.256 | 0.528 |
| Thiers13_HighSchool_Coloc | Co-location | 0.315 | 0.440 | 0.428 | 0.411 | **0.473** | 0.467 | 0.283 | 0.428 |
| Thiers13_Diaries | Survey | 0.205 | 0.351 | 0.341 | 0.351 | **0.396** | 0.388 | 0.157 | 0.205 |

Networks where each plan is best (or tied): Ours: top-k 1, Ours + discount 8, Ours + adaptive 6, Strength: top-k 1, Strength + discount 6, Strength + adaptive 8
- Ours + discount beats Strength: top-k: 18 / 26
- Ours + adaptive beats Strength: top-k: 15 / 26
- Ours + discount beats Strength + discount: 17 / 26
- Ours + adaptive beats Strength + adaptive: 10 / 26

## Outbreak reduction per network, 10% vaccinated

| Dataset | Group | Ours: top-k | Ours + discount | Ours + adaptive | Strength: top-k | Strength + discount | Strength + adaptive | Random | True SIR ranking |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LH10_Hospital | Face-to-face | 0.763 | 0.769 | 0.774 | **0.776** | 0.766 | 0.773 | 0.280 | 0.763 |
| LyonSchool_Primary | Face-to-face | 0.698 | **0.788** | 0.783 | 0.759 | 0.783 | 0.783 | 0.435 | 0.673 |
| Thiers11_HighSchool | Face-to-face | 0.667 | **0.716** | 0.702 | 0.502 | 0.670 | 0.638 | 0.378 | 0.662 |
| Thiers12_HighSchool | Face-to-face | 0.764 | **0.820** | 0.799 | 0.766 | 0.810 | 0.810 | 0.371 | 0.730 |
| Thiers13_HighSchool | Face-to-face | 0.715 | **0.827** | 0.769 | 0.769 | 0.796 | 0.785 | 0.440 | 0.617 |
| InVS13_Workplace | Face-to-face | 0.656 | **0.704** | 0.649 | 0.651 | 0.697 | 0.679 | 0.280 | 0.626 |
| InVS15_Workplace | Face-to-face | 0.714 | 0.814 | 0.807 | 0.778 | **0.815** | 0.805 | 0.429 | 0.718 |
| SFHH_Conference | Face-to-face | 0.914 | 0.907 | **0.934** | 0.929 | 0.886 | 0.933 | 0.370 | 0.923 |
| HT09_Conference | Face-to-face | 0.725 | **0.768** | 0.744 | 0.725 | 0.753 | 0.730 | 0.330 | 0.738 |
| Infectious_Museum | Face-to-face | 0.595 | **0.846** | 0.821 | 0.783 | 0.798 | 0.760 | 0.401 | 0.599 |
| Malawi_Village | Face-to-face | 0.283 | 0.524 | **0.568** | 0.378 | 0.435 | 0.421 | 0.213 | 0.279 |
| Kenya_Households | Face-to-face | 0.553 | 0.574 | **0.590** | 0.563 | 0.541 | **0.590** | 0.217 | 0.563 |
| Utah_MiddleSchool | Proximity | 0.802 | 0.847 | 0.850 | 0.838 | **0.852** | 0.849 | 0.575 | 0.802 |
| Utah_ElementarySchool | Proximity | 0.512 | 0.759 | 0.709 | 0.726 | **0.788** | 0.769 | 0.501 | 0.610 |
| Utah_MiddleSchool_1m | Proximity | 0.833 | 0.880 | 0.871 | 0.871 | **0.881** | 0.880 | 0.578 | 0.820 |
| Utah_ElementarySchool_1m | Proximity | 0.511 | 0.773 | 0.710 | 0.708 | **0.786** | 0.762 | 0.498 | 0.520 |
| Copenhagen_BT | Proximity | 0.932 | **0.942** | 0.936 | 0.934 | 0.937 | 0.939 | 0.507 | 0.927 |
| RealityMining_BT | Proximity | 0.667 | 0.717 | 0.717 | 0.697 | 0.694 | **0.734** | 0.275 | 0.667 |
| Haggle_Infocom05 | Proximity | 0.831 | 0.614 | 0.816 | **0.834** | 0.563 | 0.796 | 0.150 | 0.768 |
| LH10_Hospital_Coloc | Co-location | 0.502 | **0.614** | 0.591 | 0.473 | 0.602 | 0.602 | 0.279 | 0.572 |
| InVS13_Workplace_Coloc | Co-location | 0.656 | 0.692 | 0.688 | **0.702** | 0.693 | 0.692 | 0.313 | 0.642 |
| InVS15_Workplace_Coloc | Co-location | 0.768 | **0.801** | 0.792 | 0.782 | 0.787 | 0.795 | 0.424 | 0.763 |
| SFHH_Conference_Coloc | Co-location | 0.904 | 0.903 | **0.908** | 0.907 | 0.901 | 0.907 | 0.449 | 0.905 |
| LyonSchool_Primary_Coloc | Co-location | 0.719 | 0.732 | 0.733 | 0.725 | **0.733** | **0.733** | 0.444 | 0.726 |
| Thiers13_HighSchool_Coloc | Co-location | 0.504 | 0.675 | 0.678 | 0.671 | 0.685 | **0.687** | 0.477 | 0.587 |
| Thiers13_Diaries | Survey | 0.224 | 0.597 | 0.553 | 0.569 | **0.613** | 0.613 | 0.271 | 0.348 |

Networks where each plan is best (or tied): Ours: top-k 0, Ours + discount 10, Ours + adaptive 4, Strength: top-k 3, Strength + discount 7, Strength + adaptive 4
- Ours + discount beats Strength: top-k: 21 / 26
- Ours + adaptive beats Strength: top-k: 18 / 26
- Ours + discount beats Strength + discount: 17 / 26
- Ours + adaptive beats Strength + adaptive: 11 / 26

## By group (outbreak reduction, 10% vaccinated)

| Group | Networks | Ours: top-k | Ours + discount | Ours + adaptive | Strength: top-k | Strength + discount | Strength + adaptive | Random | True SIR ranking |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Proximity | 7 | 0.727 | 0.791 | 0.802 | 0.801 | 0.786 | 0.818 | 0.441 | 0.731 |
| Face-to-face | 12 | 0.671 | 0.755 | 0.745 | 0.698 | 0.729 | 0.726 | 0.345 | 0.658 |
| Co-location | 6 | 0.675 | 0.736 | 0.732 | 0.710 | 0.734 | 0.736 | 0.397 | 0.699 |
| Survey | 1 | 0.224 | 0.597 | 0.553 | 0.569 | 0.613 | 0.613 | 0.271 | 0.348 |

Figure: `fig_selection_curves.png`.
