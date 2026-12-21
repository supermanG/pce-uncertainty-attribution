"""Reward-model accuracies on independent hh-rlhf test preferences (CHANGES.md, RLHF row).

Scores three ensembles, trained as in the article, on 2,000 hh-rlhf test pairs (test rows
48 to 2047) that no head saw and that exclude the prompt pool (test rows 0 to 47):

- all-pairs heads: 120 heads (seeds 0 to 119) bootstrapped from the 5,000 training pairs
  (the configuration of the committed rlhf_real_results.json, that is rlhf_real.py with
  --M 120 --n 8 --n_train_pairs 5000); CHANGES.md "0.57";
- study heads: the three proxy ensembles of rlhf_real_v2.py, 120 heads each (seed blocks 0,
  1000 and 2000), bootstrapped from the first 2,500 training pairs; CHANGES.md "0.55";
- gold model: 8 heads (seeds 9000 to 9007) on training pairs 2,500 to 4,999, scored by the
  mean over its heads, as rlhf_real_v2.py defines the gold reward; CHANGES.md "gold model 0.59".

For each ensemble it prints the mean, minimum and maximum of the per-head accuracies and the
accuracy of the ensemble-mean score. A pair counts as correct when the score of the chosen
response exceeds that of the rejected one.

    python decision_studies/rlhf/independent_test_accuracy.py [out.json]
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from decision_studies.rlhf.rlhf_real import (_dialogue_split, embed_texts, heldout_pairs,
                                              train_rm_ensemble)

N_TRAIN, M = 5000, 120


def main(out=None):
    from datasets import load_dataset
    tr = load_dataset("Anthropic/hh-rlhf", split=f"train[:{N_TRAIN}]")
    ch, rj = [], []
    for c, r in zip(tr["chosen"], tr["rejected"]):
        pc, rc = _dialogue_split(c); pr, rr = _dialogue_split(r)
        ch.append(pc + " " + rc); rj.append(pr + " " + rr)
    e_ch, e_rj = embed_texts(ch, "chosen"), embed_texts(rj, "rejected")
    t_ch, t_rj = heldout_pairs(n_test=2000, n_prompts=48)

    def report(heads):
        s = np.stack([h.score(t_ch) - h.score(t_rj) for h in heads])
        a = (s > 0).mean(1)
        return dict(n_heads=len(heads), per_head_mean=float(a.mean()),
                    per_head_min=float(a.min()), per_head_max=float(a.max()),
                    ensemble_mean_score=float((s.mean(0) > 0).mean()))

    half = N_TRAIN // 2
    res = dict(n_test_pairs=int(len(t_ch)))
    res["all_pairs_heads"] = report(train_rm_ensemble(e_ch, e_rj, M, seed0=0))
    for s in range(3):
        res[f"study_heads_seed_block_{1000 * s}"] = report(
            train_rm_ensemble(e_ch[:half], e_rj[:half], M, seed0=1000 * s))
    res["gold_model"] = report(train_rm_ensemble(e_ch[half:], e_rj[half:], 8, seed0=9000))
    print(json.dumps(res, indent=2))
    if out:
        with open(out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
