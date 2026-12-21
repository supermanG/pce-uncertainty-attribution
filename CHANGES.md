# Changes since publication

Article: Nature Machine Intelligence, doi 10.1038/s42256-026-01340-7 (published 2026-12-02).

The journal has been informed of these fixes. A change to the article is planned to be published by the journal, and the re-analyses and their outputs will be added to this repository at the same time.

## The published-behavior switch

The code now defaults to the fixed behavior listed below. Setting `UQGFN_PUBLISHED=1` before calling a script, or running `python run_all.py --published`, restores the published behavior of the fixes below, with three exceptions. `run_all.py` passes the real Sachs data in both modes, because the article used the real data. The embedding cache key has no published variant, because it affects only which cache entries are reused. The summaries of `rlhf_real.py` report the skill diagnostic in both modes. The switch does not by itself regenerate every number in the article. Each study has its own driver (REPRODUCE.md), and the three pipelines of `run_all.py` are quick looks, not those drivers. The training of some GFlowNets is not seeded (REPRODUCE.md, "Random seeds and determinism"), and the published GPT-2 sampler was not seeded explicitly, so reruns need not match the archived runs exactly. Version 1.0.0, the code the article cites, remains archived at doi 10.5281/zenodo.22904515.

## Fixes

| Area | Published behavior | Fixed behavior | Files |
|---|---|---|---|
| RLHF reward-model accuracy | Measured on the last 400 training pairs, which lie inside the bootstrap pool of the heads (0.67) and inside the training pairs of the gold model (gold model 0.605) | Measured on 2,000 hh-rlhf test pairs (test rows 48 to 2047) that no head saw and that exclude the prompt pool (test rows 0 to 47). Mean per-head accuracy 0.57 for the heads of `rlhf_real.py` and 0.55 for each of the three study ensembles of `rlhf_real_v2.py`. The gold model, scored by the mean over its 8 heads as in the study, has accuracy 0.59 | `decision_studies/rlhf/rlhf_real.py`, `decision_studies/rlhf/rlhf_real_v2.py` |
| RLHF candidate generation | GPT-2 sampler not seeded explicitly (in `rlhf_real.py` its random state was set by the reward-head training that runs before it) | Sampler seeded explicitly (`seed=0`), and its generations are cached under a separate key | `decision_studies/rlhf/rlhf_real.py` (`generate_candidates`, also used by `rlhf_real_v2.py`, `rlhf_shift_mode.py`, `value_of_information/value_of_information.py` and `value_of_information/voi_acquisition.py`) |
| RLHF embedding cache | Cache key built from a tag and the number of texts only, so two different sets of texts with the same tag and size (for example two candidate pools, or the held-out pairs of runs with different settings) could share an entry | Cache key also includes the texts. With an empty cache the results are the same under either key | `decision_studies/rlhf/rlhf_real.py` |
| RLHF prompts with identical candidates | Included in the aggregated attribution summaries | Excluded from them, because the policy is uniform and nothing is attributable. The fragility sweeps over beta and n still include these prompts, with fragility 0 | `decision_studies/rlhf/rlhf_real.py` (`attribute_prompt` and `aggregate`, also used by `rlhf_real_v2.py`) |
| RLHF surrogate diagnostic | Error normalized by the variance pooled over actions | Also reports skill against the constant (training-mean) predictor, where values below 1 mean real held-out skill | `decision_studies/rlhf/rlhf_real.py` (`rlhf_real_results.json`) |
| Buchwald-Hartwig GFlowNet | log Z shares the network learning rate (1e-3) | log Z learning rate 0.1 (Malkin et al. 2022) | `experiments/buchwald_hartwig/run_experiment.py`. Through `train_gflownet` this applies to the Fig. 2 ensemble driver `experiments/buchwald_hartwig/train_single_gfn.py` and to `experiments/validation/bh_additive_validation.py`, `bh_l60.py` and `pca_vs_vae_ablation.py`. To train as in the article, set `UQGFN_PUBLISHED=1` |
| Buchwald-Hartwig member files | Proxy outputs at the 500 reference reactions | Optional argument `save_grid_outputs` of `train_and_save_member` also stores the proxy on the full grid of 4 x 3 x 16 x 24 = 4,608 reactions | `experiments/buchwald_hartwig/run_experiment.py` |
| Acquisition curves (Fig. 6d, e) | PCA fitted on all members | PCA fitted on training members only. The output is `voi_acquisition_train_only_pca.json`, so the committed `voi_acquisition.json` is not overwritten | `decision_studies/value_of_information/voi_acquisition.py` |
| SI baselines (Figs. S5, S6) | PCA and scaler fitted on training and test members | Fitted on training members, test members transformed | `experiments/baselines/run_baselines.py` |
| PCA and VAE ablation | Input scaler fitted on all members | Fitted on training members | `experiments/validation/pca_vs_vae_ablation.py` |
| Bayesian optimization seeds | Every seed reuses the same standard-normal posterior variates | Independent variates per seed | `decision_studies/bayesian_optimization/bo_oed_real.py` |
| Sachs in `run_all.py` | The runner called the Sachs experiment without a data path, so it fell back to synthetic data | The runner passes `data/sachs_real.csv` (853 observations), the data the article used. Called directly, the script still needs `--data_path data/sachs_real.csv` (REPRODUCE.md) | `run_all.py` |

The RLHF accuracy issue was reported after publication by T. Mladenovski (EIT Networks LLC).

## Commands for the numbers in this file

The output of `independent_test_accuracy.py` is committed as `results/cluster_results/rlhf_real/independent_test_accuracy.json`. The RLHF commands need a GPU, `transformers`, `datasets` and network access (REPRODUCE.md, Figure 5). `rlhf_real.py` and `rlhf_real_v2.py` write to the committed result files unless `--out` is given.

| Number | Command |
|---|---|
| 0.67 | `UQGFN_PUBLISHED=1 python decision_studies/rlhf/rlhf_real.py --M 120 --n 8 --n_train_pairs 5000` (the configuration of the committed `rlhf_real_results.json`); printed as the reward-model held-out pairwise accuracy |
| 0.57 | The same command without `UQGFN_PUBLISHED=1`, or `python decision_studies/rlhf/independent_test_accuracy.py out.json` (`all_pairs_heads`, `per_head_mean`; without an argument the script only prints) |
| 0.55 | `python decision_studies/rlhf/independent_test_accuracy.py` (`study_heads_seed_block_*`, `per_head_mean`, one entry per study ensemble) |
| 0.59 | `python decision_studies/rlhf/independent_test_accuracy.py` (`gold_model`, `ensemble_mean_score`); also printed by `python decision_studies/rlhf/rlhf_real_v2.py --M 120` as the gold held-out accuracy |
| 0.605 | `gold_accuracy` in the committed `results/cluster_results/rlhf_real/rlhf_real_v2_results.json` (0.605); `UQGFN_PUBLISHED=1 python decision_studies/rlhf/rlhf_real_v2.py --M 120` |
| 500, 4,608 | `n_ref_reactions` in `experiments/buchwald_hartwig/train_single_gfn.py`; `n_components` of the dataset in `experiments/buchwald_hartwig/run_experiment.py` |
| 853 | Rows of `data/sachs_real.csv` |

## Clarifications of the code (no change in behavior)

- The Bayesian-optimization surrogate uses a squared-exponential (RBF) kernel.
- Sparse PCE support selection uses cross-validation with min(5, L) folds for L training members.
- The Supplementary Information correlation between predictor uncertainty and fragility (cardinality-confound control) is a Pearson correlation (`corr` in `decision_studies/buchwald_hartwig/bh_confound_control.py`).
- The Sachs and molecular-design GFlowNets, the article's negative controls, keep the published training settings, in which log Z is trained at the network learning rate. The article reports no attributions for them.
- The grid-world and controlled reasoning-task GFlowNets (SI Figs. S1, S2 and S7) keep the published training settings by default. In the discrete grid world the published code never updates log Z. The option `lr_logZ` in `experiments/gridworld/run_experiment.py` trains it.

## Added

- `decision_studies/rlhf/independent_test_accuracy.py`: the accuracies of the RLHF row above.
- `surrogate_skill` in `decision_studies/common/analyze_ensemble.py`: a per-action variant of the skill diagnostic (mean over actions of the variance-normalized errors). The default analysis does not call it.
- `lean/NearShift.lean`: a corollary of Theorems T5 and T6, proved in Lean. The l1 change of a softmax policy is bounded by the spread of the logit perturbation across candidates. Since 1.1.2, `lean/AxiomCheck.lean` also audits its two theorems.
- `results/cluster_results/rlhf_real/independent_test_accuracy.json`: the output of `independent_test_accuracy.py`.
