from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"

EXPECTED = {

}

T4_CFA_MSE = {"S&P 500": "28.2%", "Exchange": "28.8%", "Traffic": "4.9%", "ETTh2": "17.9%", "Weather": "53.4%", "ETTm2": "45.9%"}
T4_ABI_MAE = {"S&P 500": "10.6%", "Exchange": "11.1%", "Traffic": "-5.7%", "ETTh2": "2.1%", "Weather": "18.0%", "ETTm2": "9.3%"}


def main():
    for name, want in EXPECTED.items():
        got = pd.read_csv(OUT / name, dtype=str).values.tolist()
        assert got == want, name
    t4 = pd.read_csv(OUT / "manuscript/table4_dataset_comparison.csv", dtype=str)
    assert len(t4) == 12
    for r in t4.to_dict("records"):
        assert r["CFA impr."] == (T4_CFA_MSE[r["Dataset"]] if r["Metric"] == "MSE" else r["CFA impr."])
        if r["Metric"] == "MAE":
            assert r["ABI impr."] == T4_ABI_MAE[r["Dataset"]]
    t5k = pd.read_csv(OUT / "table_model_comparison_knn.csv")
    assert list(t5k.model) == ["KNN"]
    assert round(t5k.cfa_mse_impr_pct.iloc[0], 1) == 28.2
    assert round(t5k.cfa_mae_impr_pct.iloc[0], 1) == 20.6
    b = pd.read_csv(OUT / "baselines_six.csv")
    assert abs(b[b.method == "gauss_gen"].mse_impr_pct.mean() - 8.609779534271553) < 1e-8
    print("selfcheck ok")


if __name__ == "__main__":
    main()
