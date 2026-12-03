# Replication package: "How Many Households Does the Law of Demand Need?"

Author: Lucas Rafael de Andrade (PPGCE/UERJ).

All scripts use fixed random seeds. The reported numbers were produced with Python 3.10.11, NumPy 2.2.6, SciPy 1.15.3, pandas 2.3.3 and matplotlib 3.10.9. A market whose smallest eigenvalue is numerically zero can be classified differently on another platform; the scripts written for the later revisions report such markets as indeterminate.
Paths below are relative to the repository root. Run each script from its own folder.

## 1. Household data (POF 2017-2018, IBGE)

1. Download from the IBGE FTP (`Orcamentos_Familiares/Pesquisa_de_Orcamentos_Familiares_2017_2018/Microdados/`):
   `Dados_20230713.zip`, `Tradutores_20230713.zip`, `Documentacao_20230713.zip`,
   `Programas_de_Leitura_20230713.zip`, `Memoria_de_Calculo_20230929.zip`, into `dados/pof2017/`.
2. Extract the five needed text files (DESPESA_COLETIVA, CADERNETA_COLETIVA, DESPESA_INDIVIDUAL,
   ALUGUEL_ESTIMADO, MORADOR) into `dados/pof2017/txt/`, extract the translators (`Tradutores`) into
   `dados/pof2017/tradutores/`, and run
   `python dados/pof2017/scripts/01_build_pof_uc.py` (about 2 minutes).
   Output (already included in this repository, so this step is optional): `dados/pof2017/out/pof_uc_categorias_nivel{3,4,5,6}.csv.gz` (11, 59, 88, 132 categories).
   Validation: weighted mean consumption R$ 3,764.51 per family per month (IBGE published value);
   see `dados/pof2017/out/README.md`.

## 2. Figures

Run from `elevacao/paper/figs/`:

| Figure | Data script | Plot script | Data file |
|---|---|---|---|
| 1 (threshold) | `make_data.py` (first block) | `plot.py` | `fig1_threshold.csv` |
| 2 (wealth), left | `make_data.py` (rich-household block) | `plot.py` | `fig3a_rich.csv` |
| 2 (wealth), right | `make_data_growth.py` | `plot.py` | `fig_wealth_growth.csv` |
| 3 (phase diagram) | closed form, no simulation | `plot.py` | none |
| 4 (POF) | `../../dirL/emp/e9_full_margin.py` (solid, additive imputation) and `../../dirL/emp/e16_multiplicative.py` (dashed, multiplicative) | `plot_fig4.py` | `../../dirL/emp/e9_results.csv`, `../../dirL/emp/e16_results.csv` |

`plot.py` also writes `fig4_pof_old_resampling.pdf`, an earlier national-resampling version of
Figure 4 that is not used in the paper.

## 3. Numbers quoted in the text that do not come from a figure

| Claim | Script |
|---|---|
| Mixture of types, c* = 5.05 (Section 3; Proposition S1 in the Online Supplement) | `elevacao/sim/d2_fixedpoint.py` |
| Phase boundary values 4.09, 3.38, 2.38, 1.33 (Proposition 5) | `elevacao/dirL/sims/t3_shift_closed.py` |
| Critical rich-household weight 29.23 (Theorem 3) | `elevacao/dirL/sims/t4_richspike.py` |
| Robust stability frequencies, 4 of 214 (Online Supplement, Section S4) | `elevacao/dirL/sims/stability_robust.py`, which certifies the four cases with Lyapunov certificates (`elevacao/dirL/sims/t4_stability.py` only searches for instability and leaves them unclassified) |
| Robust stability frequencies, 39 of 2,247 (Online Supplement, Section S4) | `elevacao/dirL/sims/stability_robust.py` |
| Full-space threshold condition in the adding-up benchmark (Section 3 and Appendix C) | `elevacao/paper/scripts_rev2/check_full_space_threshold.py` |
| Additive imputation: Figure 4 solid lines, margins, Engel-slope noise (Section 7 and Online Supplement S5); audit of the indeterminacy band (no market of Figure 4 falls in it; output in `e9_audit.out`) | `elevacao/dirL/emp/e9_full_margin.py` |
| Multiplicative imputation (cubic and spline): Figure 4 dashed lines, full-sample certificate and mean penalty, certificate by cell (Section 7) | `elevacao/dirL/emp/e16_multiplicative.py` |
| Table 1: five imputations on the same 300 markets (additive, multiplicative, multiplicative spline, PPML), decomposition of failures into common block, Schur penalty and rare block, margins; PPML full-sample and cell certificates (Section 7) | `elevacao/dirL/emp/e17_ppml_schur.py` (additive-spline row from `e15_imputations.py`, part B) |
| Active goods versus all goods in the markets of Table 1: coverage, number of active goods, all-goods pass rates, homothetic comparator h = s (Section 7) | `elevacao/dirL/emp/e19_active_full.py` (output in `e19_log.txt`) |
| Nested aggregation from 132 to 59 categories in the Table 1 markets; margins among failing markets and largest margin over the five imputations (Section 7); the script also computes canonical correlations, which the paper does not use | `elevacao/dirL/emp/e20_aggregation.py` (output in `e20_log.txt`) |
| Full-sample certificate under the additive spline (all levels) and PPML (88 categories); imputed rent share (16 percent); first-stage partial R^2 (0.64); budget shares of buyers with extreme additive elasticities; all-goods certificate in the run of Section S5 (3 percent) (Section 7 and S5) | `elevacao/dirL/emp/e21_checks.py` (output in `e21_log.txt`) |
| Sensitivity to imputed rent in the 300 markets of Table 1 with 132 categories: rent price held fixed, and budget without imputed rent with reestimated Engel curves (Section 7) | `elevacao/dirL/emp/e22_imputed_rent.py` (output in `e22_log.txt`) |
| Bootstrap of the full-sample certificate with 132 categories (multiplicative imputations); additive-spline decomposition and margin percentiles of Table 1 (Section 7) | `elevacao/dirL/emp/e18_bootstrap.py` |
| Full-sample certificate and mean penalty (additive), fitted Gaussian versus national resampling with coverage, all-goods and active-goods results, extensive-margin imputation, 11 categories on the 14 cells of the 59-category design (Section 7) | `elevacao/dirL/emp/e10_population_tests.py` (run with argument A, B, C or D; output of B in `e10_gauss_B.csv`) |
| Certificate by cell with coverage check; paired comparison of additive, additive-spline, multiplicative and multiplicative-spline imputations with the sparse-purchase diagnostics; empirical sub-Gaussian norm of v'G (Section 7 and Online Supplement S5) | `elevacao/dirL/emp/e15_imputations.py` (parts A, C, D in `e15_log_ACD.txt`, part B in `e15_log_B.txt`) |
| Stein shrinkage of Engel slopes (Online Supplement S5) | `elevacao/dirL/emp/e11_stein_shrinkage.py` (its earlier cell counts did not check coverage; use `e15_imputations.py`) |
| Direct test of sparse purchases: eigenvector mass and pass rate after removing goods with at most three buyers, additive imputation (Online Supplement S5) | `elevacao/dirL/emp/e12_sparse_test.py` |
| Whitened margin, diagonal diagnostics, means decomposition, paired homothetic sensitivity (Section 7 and Online Supplement S5) | `elevacao/dirL/emp/e13_whitened_margin.py` |
| Indeterminate draws in the homothetic check, 0.34 to 0.87-0.88 and 0.53 to 0.96-0.97; homothetic shares below 300 buyers with h = s kept exactly, 0.36 to 0.39 and 0.01 to 0.03 (Online Supplement S5) | `elevacao/dirL/emp/e14_homothetic_rare.py` |
| Buyer-count product limit, f(5) = 0.949 (Proposition 4 and Appendix E) | `elevacao/dirL/sims/sparse_model.py` |

## 4. Formal verification (Lean 4 + Mathlib)

`elevacao/lean/EmergLean/` (Lean 4.36.0). File `EmergLean/LawOfDemand.lean` proves: the counting
lemma (k < L gives a nonzero direction where the income-effect form vanishes), nonnegativity in the
homothetic case, the double-root identity behind c*(rho) in two forms, and uniqueness of the
clearing price under strict monotonicity. Build with `lake exe cache get` then `lake build`.
`Axioms.lean` prints the axioms used (only propext, Classical.choice, Quot.sound; no sorry).

## 5. License

Code: MIT License. The processed POF files are derived from public IBGE microdata.
