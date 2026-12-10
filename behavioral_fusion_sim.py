"""
Behavioural attacker-tendency simulator for the cold-path fusion layer.

Why this exists
---------------
The original fusion training set (``fusion_model.py``) drew three branch
confidences uniformly at random and then LABELLED them with a hand-written
rule ("attack if any branch > 0.8, or two branches > 0.4"). Both the training
and the test labels came from that same rule, so the ~99% score only showed
that XGBoost could reproduce the rule -- not that the rule matches real
attacker behaviour. The assumption lived in the LABEL, which is circular.

This module moves the assumption out of the label and into the DATA
GENERATION, so the model has real joint structure to learn instead of being
handed the answer:

  * A real coordinated multi-vector campaign is run by ONE operator, so the
    branches it drives rise TOGETHER -- they share a latent "attack
    intensity" rather than moving independently. That shared latent is the
    correlation a model can actually learn ("two branches elevated together").
  * A single-vector attack drives exactly one branch hard and leaves the
    others at baseline.
  * Benign traffic keeps all branches low -- BUT a legitimate burst (a flash
    crowd, a backup job, a busy hour) can push ONE branch moderately high on
    its own. These are the look-alikes, and they overlap the single-vector
    attacks on purpose: they stop the model (and expose the old rule) from
    treating "any elevation" as an attack.

The label is the GROUND-TRUTH scenario the window was generated from (attack
or benign), NOT a function of the confidences. So separating attack from
benign now requires learning the joint distribution, which is the whole point.

Honest limits
-------------
This is still synthetic, and it still encodes *my* assumptions about how
attackers drive the branches -- it is not real labelled multi-vector incident
data. The gain over the old approach is only that the assumptions now live in
an inspectable behavioural model instead of in a labelling rule stamped onto
noise, so they can be argued with and swapped for real captures later. A high
score here means "learned to separate my simulated attacks from my simulated
benign traffic", not real-world accuracy.
"""

from __future__ import annotations

import numpy as np

#: Feature order the fusion model consumes, matching fusion_model.py.
FEATURE_NAMES = ("syn_conf", "udp_conf", "gen_conf",
                 "syn_rate", "udp_orphan", "gen_fanin")

BRANCHES = ("syn", "udp", "gen")

#: Campaign types: which branches a single operator drives together. The
#: multi-branch rows are the ones that carry the correlation the old random
#: data never had.
CAMPAIGNS = {
    "syn_flood":      ("syn",),
    "udp_reflection": ("udp",),
    "generic_flood":  ("gen",),
    "syn_udp":        ("syn", "udp"),
    "syn_gen":        ("syn", "gen"),
    "udp_gen":        ("udp", "gen"),
    "triple":         ("syn", "udp", "gen"),
}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _benign_window(rng):
    """All branches low; ~15% of windows carry a legit single-branch burst."""
    logit = rng.normal(-3.0, 0.6, size=3)
    if rng.random() < 0.15:
        b = rng.integers(0, 3)
        # A real burst elevates ONE branch moderately -- overlapping the weak
        # end of a single-vector attack. This is the look-alike cohort.
        logit[b] += rng.uniform(1.5, 3.3)
    return _sigmoid(logit), "benign", 0


def _attack_window(rng):
    """Pick a campaign; its active branches share one latent intensity."""
    name = rng.choice(list(CAMPAIGNS))
    active = CAMPAIGNS[name]
    logit = rng.normal(-3.0, 0.6, size=3)        # inactive branches stay low
    intensity = rng.uniform(1.0, 4.0)            # shared operator intensity
    for b in active:
        i = BRANCHES.index(b)
        # Driven by the SHARED intensity (hence active branches correlate)
        # plus per-branch noise, so no two look identical.
        logit[i] = -1.0 + 1.3 * intensity + rng.normal(0.0, 0.5)
    return _sigmoid(logit), name, 1


def _evidence(rng, syn, udp, gen):
    """Supporting features derived consistently from the confidences."""
    syn_rate = syn * rng.uniform(800, 1500)
    udp_orphan = 0.9 if udp > 0.5 else rng.uniform(0.0, 0.2)
    gen_fanin = gen * rng.uniform(30000, 45000)
    return syn_rate, udp_orphan, gen_fanin


def generate(n=4000, attack_fraction=0.4, seed=7):
    """Generate a behavioural fusion dataset.

    Returns
    -------
    X : (n, 6) float array -- FEATURE_NAMES order
    y : (n,) int array      -- 1 = attack, 0 = benign (ground truth scenario)
    subtype : (n,) str array -- campaign name or "benign", for inspection
    """
    rng = np.random.default_rng(seed)
    X, y, subtype = [], [], []
    for _ in range(n):
        if rng.random() < attack_fraction:
            conf, name, label = _attack_window(rng)
        else:
            conf, name, label = _benign_window(rng)
        syn, udp, gen = conf
        X.append([syn, udp, gen, *_evidence(rng, syn, udp, gen)])
        y.append(label)
        subtype.append(name)
    return np.array(X), np.array(y), np.array(subtype)


def old_rule(syn, udp, gen):
    """The original hand-written labelling rule, for comparison only."""
    strong_any = max(syn, udp, gen) > 0.8
    moderate_count = sum(1 for v in (syn, udp, gen) if v > 0.4)
    return 1 if (strong_any or moderate_count >= 2) else 0


def _train_model(X_train, y_train):
    """XGBoost if available, else sklearn's histogram GBM (same family)."""
    try:
        from xgboost import XGBClassifier
        model = XGBClassifier(n_estimators=120, max_depth=3,
                              eval_metric="logloss", random_state=0)
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        model = HistGradientBoostingClassifier(max_depth=3, random_state=0)
    model.fit(X_train, y_train)
    return model


if __name__ == "__main__":
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score, precision_score, recall_score

    X, y, subtype = generate(n=6000, seed=7)
    print(f"Generated {len(y)} windows -- {y.mean():.1%} attack")
    print("Campaign mix:")
    names, counts = np.unique(subtype, return_counts=True)
    for nm, c in sorted(zip(names, counts), key=lambda t: -t[1]):
        print(f"  {nm:16s} {c}")

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=1)
    model = _train_model(Xtr, ytr)
    proba = model.predict_proba(Xte)[:, 1]
    pred = (proba >= 0.5).astype(int)

    print("\n=== Learned model (labels = ground-truth scenario, not a rule) ===")
    print(f"  ROC-AUC   : {roc_auc_score(yte, proba):.3f}")
    print(f"  precision : {precision_score(yte, pred):.3f}")
    print(f"  recall    : {recall_score(yte, pred):.3f}")

    # How well does the OLD rule do against the behavioural ground truth?
    rule_pred = np.array([old_rule(r[0], r[1], r[2]) for r in Xte])
    print("\n=== Old hand-written rule vs the same ground truth ===")
    print(f"  precision : {precision_score(yte, rule_pred):.3f}")
    print(f"  recall    : {recall_score(yte, rule_pred):.3f}")
    print("  The rule misses low-intensity single-vector attacks and fires on")
    print("  legitimate single-branch bursts -- exactly the look-alike cases the")
    print("  behavioural data contains and the random-triple data never did.")
