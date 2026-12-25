"""Short synthetic convergence smoke tests verifying every model learns real signal."""

from recsys.benchmark import run_benchmark


def test_all_models_converge_on_synthetic_dataset():
    result = run_benchmark(
        dataset_name="synthetic",
        epochs=6,
        autorec_epochs=25,
        batch_size=64,
        embed_dim=8,
        max_seq_len=12,
        seed=42,
    )
    by_name = {m["model"]: m for m in result["metrics"]}

    for name in ("U-AutoRec", "I-AutoRec"):
        m = by_name[name]
        assert m["train_curve"][-1] < m["train_curve"][0] * 0.80, f"{name} did not reduce train RMSE >20%"
        assert m["rmse"] < 1.8

    assert by_name["Wide & Deep (Rating)"]["train_curve"][-1] < by_name["Wide & Deep (Rating)"]["train_curve"][0]

    for name in ("Wide & Deep", "PNN (IPNN)", "DCN-v2", "DIN", "DIEN"):
        m = by_name[name]
        assert m["train_curve"][-1] < m["train_curve"][0], f"{name} loss did not decrease"
        assert m["auc"] > 0.65, f"{name} achieved weak AUC={m['auc']}"
