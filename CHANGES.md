# Changes since publication

Article: Nature Machine Intelligence, doi 10.1038/s42256-026-01340-7 (published 2026-12-02).

The journal has been informed of these fixes. A change to the article is planned to be published by the journal, and the re-analyses and their outputs will be added to this repository at the same time.

## The published-behavior switch

The code now defaults to the fixed behavior listed below. Setting `UQGFN_PUBLISHED=1` before calling a script, or running `python run_all.py --published`, restores the published behavior of every code path changed here. The switch does not by itself regenerate every number in the article. The studies have their own drivers (REPRODUCE.md), and `run_all.py` runs only three of them. The training of some GFlowNets is not seeded (REPRODUCE.md, "Random seeds and determinism"), and the published GPT-2 sampler was unseeded, so reruns differ from the archived runs by training and sampling noise. Version 1.0.0, the code the article cites, remains archived at doi 10.5281/zenodo.22904515.

## Fixes

| Area | Published behavior | Fixed behavior | Files |
|---|---|---|---|
| RLHF reward-model accuracy | Measured on the last 400 training pairs, which lie inside the bootstrap pool of the heads (0.67) | Measured on 2,000 hh-rlhf test pairs (test rows 48 to 2047) that no head saw and that exclude the prompt pool (test rows 0 to 47). Mean per-head accuracy 0.57 for the heads of `rlhf_real.py` and 0.55 for each of the three study ensembles of `rlhf_real_v2.py`. The gold model, scored by the mean over its 8 heads as in the study, has accuracy 0.59 | `decision_studies/rlhf/rlhf_real.py`, `decision_studies/rlhf/rlhf_real_v2.py` |
| RLHF candidate generation | GPT-2 sampler unseeded | Sampler seeded (`seed=0`), and its generations are cached under a separate key | `decision_studies/rlhf/rlhf_real.py` |
| RLHF embedding cache | Cache key built from a tag and the number of texts only, so two candidate pools of the same size could share an entry | Cache key also includes the texts | `decision_studies/rlhf/rlhf_real.py` |
| RLHF prompts with identical candidates | Included in the aggregated attribution summaries | Excluded from them, because the policy is uniform and nothing is attributable. The fragility sweeps over beta and n still include these prompts, with fragility 0 | `decision_studies/rlhf/rlhf_real.py` |
| RLHF surrogate diagnostic | Error normalized by the variance pooled over actions | Also reports skill against the constant (training-mean) predictor, where values below 1 mean real held-out skill | `decision_studies/rlhf/rlhf_real.py` (also used by `rlhf_real_v2.py`) |
| Buchwald-Hartwig GFlowNet | log Z shares the network learning rate (1e-3) | log Z learning rate 0.1 (Malkin et al. 2022) | `experiments/buchwald_hartwig/run_experiment.py`; through `train_gflownet` this also applies to `experiments/validation/bh_additive_validation.py`, `bh_l60.py` and `pca_vs_vae_ablation.py` |
| Buchwald-Hartwig member files | Proxy outputs at the 500 reference reactions | Optional argument `save_grid_outputs` of `train_and_save_member` also stores the proxy on the full grid of 4 x 3 x 16 x 24 = 4,608 reactions | `experiments/buchwald_hartwig/run_experiment.py` |
| Acquisition curves (Fig. 6d, e) | PCA fitted on all members | PCA fitted on training members only. The output is `voi_acquisition_train_only_pca.json`, so the committed `voi_acquisition.json` is not overwritten | `decision_studies/value_of_information/voi_acquisition.py` |
| SI baselines (Figs. S5, S6) | PCA and scaler fitted on training and test members | Fitted on training members, test members transformed | `experiments/baselines/run_baselines.py` |
| PCA and VAE ablation | Input scaler fitted on all members | Fitted on training members | `experiments/validation/pca_vs_vae_ablation.py` |
| Bayesian optimization seeds | Every seed reuses the same standard-normal posterior variates | Independent variates per seed | `decision_studies/bayesian_optimization/bo_oed_real.py` |
| Sachs in `run_all.py` | The runner called the Sachs experiment without a data path, so it fell back to synthetic data | The runner passes `data/sachs_real.csv` (853 observations), the data the article used. Called directly, the script still needs `--data_path data/sachs_real.csv` (REPRODUCE.md) | `run_all.py` |

The RLHF accuracy issue was reported after publication by T. Mladenovski (EIT Networks LLC).

## Commands for the numbers in this file

| Number | Command |
|---|---|
| 0.67 | `UQGFN_PUBLISHED=1 python decision_studies/rlhf/rlhf_real.py --M 120 --n 8 --n_train_pairs 5000` (the configuration of the committed `rlhf_real_results.json`); printed as the reward-model held-out pairwise accuracy |
| 0.57 | The same command without `UQGFN_PUBLISHED=1`, or `python decision_studies/rlhf/independent_test_accuracy.py` (`all_pairs_heads`, `per_head_mean`) |
| 0.55 | `python decision_studies/rlhf/independent_test_accuracy.py` (`study_heads_seed_block_*`, `per_head_mean`, one entry per study ensemble) |
| 0.59 | `python decision_studies/rlhf/independent_test_accuracy.py` (`gold_model`, `ensemble_mean_score`); also printed by `rlhf_real_v2.py` as the gold held-out accuracy |
| 500, 4,608 | `n_ref_reactions` in `experiments/buchwald_hartwig/train_single_gfn.py`; `n_components` of the dataset in `experiments/buchwald_hartwig/run_experiment.py` |
| 853 | Rows of `data/sachs_real.csv` |

## Clarifications of the code (no change in behavior)

- The Bayesian-optimization surrogate uses a squared-exponential (RBF) kernel.
- Sparse PCE support selection uses cross-validation with min(5, L) folds for L training members.
- The Supplementary Information correlation between predictor uncertainty and fragility is a Pearson correlation.
- The Sachs and molecular-design GFlowNets, the article's negative controls, keep the published training settings, in which log Z is trained at the network learning rate. The article reports no attributions for them.
- The grid-world and controlled reasoning-task GFlowNets (SI Figs. S1, S2 and S7) keep the published training settings by default. In the discrete grid world the published code never updates log Z. The option `lr_logZ` in `experiments/gridworld/run_experiment.py` trains it.

## Added

- `decision_studies/rlhf/independent_test_accuracy.py`: the accuracies of the RLHF row above.
- `surrogate_skill` in `decision_studies/common/analyze_ensemble.py`: a helper for the same skill diagnostic. The default analysis does not call it.
- `lean/NearShift.lean`: a corollary of Theorems T5 and T6, proved in Lean. The l1 change of a softmax policy is bounded by the spread of the logit perturbation across candidates.
