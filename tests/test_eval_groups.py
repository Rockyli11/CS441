import pandas as pd

from pageguard.eval.report import comparison_pairs, seed_groups, seed_summary

MODELS = [
    "tfidf_lr_text",
    "deberta_C1_dom",
    "pageguard_C1_s0_r1",
    "pageguard_C1_s1_r1",
    "pageguard_C1_s0",
    "pageguard_C1_s1",
]


def test_seed_groups_split_rounds():
    groups = seed_groups(MODELS)
    assert groups == {
        "pageguard_C1_r1 (seed mean)": ["pageguard_C1_s0_r1", "pageguard_C1_s1_r1"],
        "pageguard_C1 (seed mean)": ["pageguard_C1_s0", "pageguard_C1_s1"],
    }


def test_comparison_pairs():
    pairs = comparison_pairs(MODELS, seed_groups(MODELS), "tfidf_lr_text")
    assert ("pageguard_C1_s0", "pageguard_C1_s0_r1") in pairs
    assert ("pageguard_C1 (seed mean)", "pageguard_C1_r1 (seed mean)") in pairs
    assert ("pageguard_C1 (seed mean)", "tfidf_lr_text") in pairs
    assert all(b != "deberta_C1_dom" for _, b in pairs)


def test_seed_summary_mean_and_sd():
    main = pd.DataFrame({"model": ["pageguard_C1_s0", "pageguard_C1_s1"], "auc": [0.9, 1.0]})
    out = seed_summary(main, {"g": ["pageguard_C1_s0", "pageguard_C1_s1"]}).set_index("stat")
    assert abs(out.loc["mean", "auc"] - 0.95) < 1e-9
    assert abs(out.loc["sd", "auc"] - 0.0707107) < 1e-6
