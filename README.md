# Reproducibility package: replenishment and green-technology decisions under a firm-wide annual carbon allowance

Code, run files and tables behind Sections 5-7 and Appendix B of the paper "Data-calibrated replenishment and
green-technology decisions under a firm-wide annual carbon allowance: a structure-exploiting memetic approach"
(Jananee KK and Kavitha K, Vellore Institute of Technology). The package holds only the methods that the paper reports.

## Quick start
```
pip install -r requirements.txt
python3 analyse_memetic.py          # Tables 6-7 (memetic NSGA-II, main and hard sets), about 15 s
python3 analyse_real_case.py        # Table 9 (calibrated 100-item case), under 1 s
python3 analyse_revision_checks.py  # budget overruns (Sections 5.4, 6.6) and the 0.3% price-gap figure (Section 7.2)
python3 check_bisection_monotone.py # penalty-bisection monotonicity check (Section 5.3), about 1.5 min
python3 analyse_final.py            # Tables 2-5, ablation and Section 7 tables
```
The analysis scripts read the saved run files in `runs/` and do not rerun the experiments.


## Proposed method and case study (added 29 Dec 2026)
- `memetic.py`: the memetic NSGA-II (Section 5.5, Appendix B.4): decomposition seed plus the moves N1, N2, N4, D2 and D3,
  applied with probability 0.2. The design was fixed before testing and not tuned.
- `run_memetic.py`: memetic runs on the main set (`runs/mem_main_*`, 10 runs) and the hard set (`runs/mem_hard_*`, 5 runs).
- `analyse_memetic.py`: Tables 6-7; writes `mem_final_*` and `mem_reference_fronts_final.npz` (reference fronts with the
  memetic runs added).
- `real_case.py`: the calibrated instances of Section 6.8 (Table 8). The M5 demand (`D0`) and price (`p`) values are
  written in the file: four California stores (CA_1-CA_4), FOODS department, items with fewer than 5% zero-sale days in
  2014-15, top 100 by 2015 units. The M5 data themselves are not redistributed here; they are available from the
  M5 Forecasting competition on Kaggle. DESNZ 2026 factors and the carbon prices are given with their sources in the
  file. Every other parameter is an assumption, listed in `ASSUME`.
- `real_run.py`: case-study runs, 3 per method, budget 6,000 decoder calls, capacity at 50% of the unconstrained use.
  `python3 real_run.py base memetic,hybrid,seeded` and `python3 real_run.py hiprice memetic,hybrid,seeded`
  (synthetic prices 0.12/0.08). Run files: `runs/real100_*`.
- `llh_gap.py` and `runs/real100*_hybridG_*`: the hybrid with the two extra moves G1 and G2 discussed in Section 6.8.
  `analyse_real_case.py` does not score these runs.
- `analyse_real_case.py`: Table 9; writes `real_case_results.csv`.
- `analyse_revision_checks.py`: decoder calls above the common nominal budget (NSGA-II up to 38, the hybrid 1, the
  others 0) and the price-gap profit change (mean -0.303%, negative in all five instances).
- `check_bisection_monotone.py`: 2,880,000 penalty steps; expected output "increases 0 feasibility flips 0".

## Requirements
Python 3.10 or later, numpy and pandas (no scipy). The software versions used are in `versions_computer.txt`.
The runs were made on a four-core laptop virtual machine.

## Files
- `mi_model.py`: model, instance generator (`make_instance`) and numerical decoder (`Problem._evaluate`).
- `mi_solvers.py`: archive, NSGA-II and MOPSO.
- `mi_solvers2.py`: item tables, item decomposition (`lagdec`), the problem-specific LLHs N1-N8 and the hyper-heuristic loop.
- `run_v3.py`: decomposition front and seed (60 points spaced evenly by rank along the front).
- `run_v4.py`: seeded NSGA-II and MOEA/D.
- `run_v5.py`: hard instances, the four decomposition-setting moves D1-D4 (LLHS3 = 13 LLHs) and the hybrid on the hard set.
- `run_final.py`: the final hybrid on the main set, the ablation (no price moves, no seed) and the managerial sweeps.
- `run_experiments.py`, `gate_b_exact.py`, `run_v2.py`: unseeded NSGA-II and MOPSO, the N = 5 enumeration and the stand-alone decomposition. These scripts also run exploratory variants that the paper does not report. Only the run tags listed below are used.
- `analyse.py`: metric helpers (hypervolume, IGD, Wilcoxon signed-rank test, Holm correction).
- `analyse_final.py`: recomputes every table of Section 6 and the managerial table of Section 7 from the run files.

## Method names and run files (`runs/`)
| Paper name | Main set (N = 5-50, 10 runs) | Hard set (N = 20-200, 5 runs) |
|---|---|---|
| Hybrid | `fin_hybrid_*` | `v5_*_hyb2-random_*` |
| Hybrid without decomposition-setting moves | `v3_*_hyb-random_*` | `v5_*_hyb-random_*` |
| Seeded NSGA-II | `v4_*_nsga2-seeded_*` | `v5_*_nsga2-seeded_*` |
| MOEA/D | `v4_*_moead_*` | - |
| NSGA-II | `main_*_nsga2_*` | - |
| MOPSO | `main_*_mopso_*` | - |
| Decomposition | `v2_*_lagdec_r0` | `v5_*_decomposition_r0` |
| Ablation | `fin_noprice_*`, `fin_noseed_*` (main N = 50) | `fin_noprice-hard_*`, `fin_noseed-hard_*` (N = 100) |
| Managerial sweeps | `fin_man_allowance_unequal_*`, `fin_man_tech_budget_*`, `fin_man_capacity_*`, `audit_pricegap_*` (reported); `fin_man_allowance_equal_*`, `fin_man_price_gap_*` (not reported; the latter superseded) | - |

Each run file stores the final front `F` as (-profit per year, emissions per year), the run time and the number of distinct decoder calls. Decomposition files keep only the non-dominated front.
`exact_front_N5_s*.csv` hold the enumerated fronts for N = 5.

## Validation and audit scripts (added 24 Dec 2026)
- `validate_single_item.py`: Li et al. (2026) Table 2 optimum, every row of Table 5, the 1,250 kg threshold of Section 4.2 and the decoder's 0.0001% single-item gap (Section 5.1). Inputs are written in the script. About 25 s.
- `validate_hold_regime.py`: Lemma 1 monotonicity on the decoder, frequency of the hold condition at the base allowance, and the decoder's loss when the hold regime is constructed (Section 5.1). Numerical observations, not a proof. About 20 s.
- `audit_checks.py`: decoder grid resolution, Proposition 1 premises, decomposition agreement, reference fronts built without the compared methods, and budget accounting; writes `audit_*.csv`. About 75 s.
- `audit_pricegap_fixed.py`: the one-at-a-time price-gap rerun of Section 7.2 (75 runs, `runs/audit_pricegap_*`). About 4 minutes.
- `regimes_exact.py`, `calibration_sensitivity.py`, `make_figure1.py`: Section 7.1 regime enumeration, cost-scaling check and Figure 1 (about 2 minutes). They replace the separate `allowance_and_managerial` archive, whose README, managerial scripts and figure script are out of date.
- `analyse_managerial_corrected.py`: Section 7.2 and the last paragraph of Section 7.1, with one emissions baseline per instance; asserts every printed value. `analyse_final.py` calls it.

## Tables
- `final_main_metrics.csv`, `final_main_summary.csv`, `final_main_tests.csv`: Tables 2 and 3.
- `final_hard_metrics.csv`, `final_hard_summary.csv`, `final_hard_tests.csv`: Table 4.
- `final_ablation_metrics.csv`, `final_ablation_tests.csv`: the ablation table (Section 6.4).
- `managerial_corrected_summary.csv`, `managerial_corrected_runs.csv`: Section 7.2 and the allowance gains of Section 7.1. The earlier `managerial_final*.csv` used a moving baseline and are not included.
- `reference_fronts_final.npz`, `reference_fronts_hard.npz`: the combined reference fronts.

## Reproduce
Tables only, from the run files (a few minutes): `python3 analyse_final.py`.
All runs from scratch: `python3 gate_b_exact.py`, then `run_experiments.py`, `run_v2.py`, `run_v3.py`, `run_v4.py`, `run_v5.py` and `run_final.py`. This takes about two days on four cores. Every script skips run files that already exist, so an interrupted batch can be restarted.

## Seeds
Main instances: N = 5: 101-105, N = 10: 111-115, N = 20: 121-125, N = 50: 131-135. Hard instances: N = 20: 221-225, N = 50: 251-255, N = 100: 301-305, N = 200: 401-405. Run r uses random seed r.

## Known limitations of the package
- `gate_b_exact.py` writes the enumerated fronts with 6 significant digits (effect on relative hypervolume below 1e-5).
- `analyse_final.py` records the enumeration's evaluation count as 1,167,360 for every N = 5 instance; instance 102 has 100 technology combinations, so its count is 1,228,800. Hypervolumes are unaffected.
- The run files do not record the number of infeasible decoder calls.
- Run times were measured with three runs in parallel on a four-core virtual machine; the main-set hybrid and seeded NSGA-II runs were timed in different batches.
- Supplementary Table S1 (`supplementary-table-S1-screened-papers-v1.1-update10-2026-12-17.csv`) is deposited beside this archive, not inside it.
- Repository and DOI: to be completed after deposit.
