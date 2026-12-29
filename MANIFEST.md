# Manifest: manuscript items, scripts and outputs

| Manuscript item | Script | Output file(s) | Check |
|---|---|---|---|
| Section 3.2 formulas | `audit_checks.py` (decomposition agreement), `validate_single_item.py` | console | both PASS |
| Section 4.1 Lemma 1, hold case (numerical) | `validate_hold_regime.py`, `audit_checks.py` | `audit_prop1_premises.csv` | H1, H3 PASS; H2 reported (1 of 100) |
| Section 4.2 threshold 1,250 kg | `validate_single_item.py` (V3) | console | PASS |
| Section 5.1 decoder vs continuous, 0.0001% | `validate_single_item.py` (V4) | console | PASS (largest gap 0.00010%) |
| Section 5.1 grid resolution (290 solutions) | `audit_checks.py` | `audit_grid_resolution.csv` | regenerated exactly |
| Section 5.2 decomposition agreement (1,152 policies) | `audit_checks.py` | console | 4.2e-16 |
| Section 5.4 budget accounting | `audit_checks.py` | `audit_budget_accounting.csv` | regenerated exactly |
| Section 6.1 reference sensitivity | `audit_checks.py` | `audit_reference_sensitivity.csv` | regenerated exactly |
| Table 2, Table 3 (main set) | `analyse_final.py` | `final_main_metrics.csv`, `final_main_summary.csv`, `final_main_tests.csv` | regenerated exactly |
| Section 6.2 enumeration | `gate_b_exact.py`, `analyse_final.py` | `exact_front_N5_s*.csv` | regenerated exactly |
| Ablation table (Section 6.4) | `analyse_final.py` | `final_ablation_metrics.csv`, `final_ablation_tests.csv` | regenerated exactly |
| Table 4 (hard set) | `analyse_final.py` | `final_hard_metrics.csv`, `final_hard_summary.csv`, `final_hard_tests.csv` | regenerated exactly |
| Table 5 (source model) | `validate_single_item.py` (V1, V2) | console | PASS |
| Section 7.1 regimes and cost scalings, Figure 1 | `regimes_exact.py`, `calibration_sensitivity.py`, `make_figure1.py` | `regimes_exact.csv`, `calibration_sensitivity.csv`, `fig_allowance_regimes.png` | regenerated; values identical to the earlier cloud outputs |
| Section 7.1 allowance gains (1.7%, 1.1%, 1.6) | `analyse_managerial_corrected.py` | `managerial_corrected_summary.csv` | asserted |
| Section 7.2 table and text | `audit_pricegap_fixed.py`, `analyse_managerial_corrected.py` | `managerial_corrected_*.csv` | asserted |
| Section 5.3 bisection monotonicity | `check_bisection_monotone.py` | console | 2,880,000 steps, 0 increases, 0 flips |
| Sections 5.4, 6.6 nominal-budget overruns | `analyse_revision_checks.py` | console | NSGA-II 38, hybrid 1, others 0 |
| Tables 6-7 (memetic, main and hard sets) | `analyse_memetic.py` | `mem_final_*_metrics.csv`, `mem_final_*_summary.csv`, `mem_final_*_tests.csv` | regenerated exactly |
| Table 8 (calibration) | `real_case.py` | values in the file | - |
| Table 9 (calibrated case) | `real_run.py`, `analyse_real_case.py` | `real_case_results.csv` | regenerated; matches Table 9 |
| Section 7.2 price gap, about 0.3% | `analyse_revision_checks.py` | console | -0.303%, all five negative |

Tests executed on 24 Dec 2026 from a clean copy of this archive: analyse_final.py, validate_single_item.py, validate_hold_regime.py and audit_checks.py (all passed; every Section 6 and 7 table regenerated with largest difference 0); regimes_exact.py and calibration_sensitivity.py (regenerated). Not re-run: the experiment scripts themselves (about two days), except the 75-run price-gap rerun.

Tests executed on 29 Dec 2026 from a clean copy of this archive: analyse_memetic.py (all memetic tables regenerated,
largest difference 0), analyse_real_case.py, analyse_revision_checks.py and check_bisection_monotone.py (all passed).
Not re-run: the memetic and case-study experiment runs themselves.
