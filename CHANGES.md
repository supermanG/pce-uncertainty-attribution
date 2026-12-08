# Changes since publication

Article: Nature Machine Intelligence, doi 10.1038/s42256-026-01340-7 (published 2026-12-02).

A correction to the article is in preparation with the journal.

## Reproducing the published numbers

The code now defaults to the fixed behavior listed below. To reproduce every number printed in the published article, run

```bash
python run_all.py --published
```

or set `UQGFN_PUBLISHED=1` before calling any script. The published release remains archived under its own Zenodo version.

## Fixes

| Area | Published behavior | Fixed behavior | Files |
|---|---|---|---|
| RLHF reward-model accuracy | Measured on the last 400 training pairs, which lie inside the bootstrap pool of the heads (0.67) | Measured on 2,000 hh-rlhf test pairs that no head saw and that exclude the prompt pool (0.57 per head, 0.55 for the study heads, gold model 0.59) | `decision_studies/rlhf/rlhf_real.py`, `decision_studies/rlhf/rlhf_real_v2.py` |
| RLHF candidate generation | GPT-2 sampler unseeded | Sampler seeded (`seed=0`), cached under a separate key | `decision_studies/rlhf/rlhf_real.py` |
| RLHF prompts with identical candidates | Included in the means | Skipped, because the policy is uniform and nothing is attributable | `decision_studies/rlhf/rlhf_real.py` |
| Surrogate diagnostic | Error normalized by the variance pooled over actions | Also reports skill against the constant (training-mean) predictor, where values below 1 mean real held-out skill | `decision_studies/rlhf/rlhf_real.py`, `decision_studies/common/analyze_ensemble.py` |
| Buchwald-Hartwig GFlowNet | log Z shares the network learning rate (1e-3), and the trajectory-balance loss does not converge | log Z learning rate 0.1 (Malkin et al. 2022). All members converge, with trained policies within total variation 0.012 of the exact target policy | `experiments/buchwald_hartwig/run_experiment.py` |
| Buchwald-Hartwig member files | Proxy outputs at the 500 reference reactions | Optional `save_grid_outputs` also stores the proxy on the full 4,608-reaction grid | `experiments/buchwald_hartwig/run_experiment.py` |
| Acquisition curves (Fig. 6d, e) | PCA fitted on all members | PCA fitted on training members only | `decision_studies/value_of_information/voi_acquisition.py` |
| SI baselines (Figs. S5, S6) | PCA and scaler fitted on training and test members | Fitted on training members, test members transformed | `experiments/baselines/run_baselines.py` |
| PCA and VAE ablation | Input scaler fitted on all members | Fitted on training members | `experiments/validation/pca_vs_vae_ablation.py` |
| Bayesian optimization seeds | Every seed reuses the same standard-normal posterior variates | Independent variates per seed | `decision_studies/bayesian_optimization/bo_oed_real.py` |
| Sachs in `run_all.py` | The runner called the Sachs experiment without a data path, so it fell back to synthetic data | The runner passes `data/sachs_real.csv` (853 observations), the data the article used | `run_all.py` |

## Clarifications of the code (no change in behavior)

- The Bayesian-optimization surrogate uses a squared-exponential (RBF) kernel.
- Sparse PCE support selection uses five-fold cross-validation.
- The Supplementary Information correlation between predictor uncertainty and fragility is a Pearson correlation.
- The Sachs and molecular-design GFlowNets, the article's negative controls, keep the published training settings. At these settings trajectory balance does not converge (log Z is trained at the network learning rate). This is the source of the training noise the article reports for these settings (training-noise fraction about 0.8 and 1.0), and the article reports no attributions for them. Retraining member 0 of Sachs gives a final trajectory-balance loss of 1.9e7.

- The SI validation settings (grid worlds, SI Figs. S1 and S2, and the controlled reasoning task, SI Fig. S8) do not pass the applicability diagnostic. A pre-registered rerun found that, under the published implementation, training noise makes up 41 to 119% of the ensemble variance, depending on the step and the surrogate has no held-out skill against the constant predictor (median 1.47, 1.69 and 2.45). With log Z trained (option `lr_logZ` in `experiments/gridworld/run_experiment.py`), neither condition is met on the published or on independent reward draws. The attributions in these figures are withdrawn in the forthcoming correction. The settings remain in the code as further cases where the diagnostic abstains.

## Added

- `lean/NearShift.lean`: a corollary of Theorems T5 and T6, proved in Lean. The l1 change of a softmax policy is bounded by the spread of the logit perturbation across candidates.
- Pre-registered re-analyses and their outputs will accompany the correction.
