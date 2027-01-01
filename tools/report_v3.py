"""Xuất bảng đánh giá từ kết quả đã lưu, giữ nguyên các tệp T4."""
import pandas as pd

from petlens.calibration import RUN, OUT
from tools.colab_multiseed import seed42


def summarize(name, df):
    if not df.image_id.is_unique or df.accepted.dtype != bool:
        raise ValueError("Trùng ID hoặc quyết định không hợp lệ.")
    known = df.scope == "known"
    novel = df.scope == "unknown_breed"
    accepted = known & df.accepted
    correct = accepted & (df.breed == df.prediction)
    return dict(dataset=name, known=known.sum(), accepted=accepted.sum(), correct=correct.sum(),
                acceptance=accepted[known].mean(), accuracy_accepted=correct[accepted].mean(),
                accuracy_all=correct[known].mean(), unknown=novel.sum(),
                rejected=(~df.accepted & novel).sum(), rejection=(~df.accepted[novel]).mean())


def main():
    OUT.mkdir(exist_ok=True)
    source = RUN / "results"
    seeds = pd.read_csv(source / "multiseed_resnet.csv").set_index("seed")
    if seeds.index.tolist() != [42, 123, 2025]:
        raise ValueError("Sai danh sách seed.")
    row = seed42(RUN)
    for key in ("test_top1_raw", "test_macro_f1_raw"):
        if pd.notna(seeds.at[42, key]) and seeds.at[42, key] != row[key]:
            raise ValueError(f"Seed 42 lệch {key}.")
        seeds.at[42, key] = row[key]
        if not seeds[key].between(0, 1).all():
            raise ValueError(f"Thiếu hoặc sai {key}.")
    seeds.to_csv(OUT / "multiseed_resnet.csv", lineterminator="\n")
    print(seeds.agg(["mean", "std"]).to_string())
    prev = pd.read_csv(source / "v3_prev_round_predictions.csv")
    fresh = pd.read_csv(source / "v3_fresh_predictions.csv")
    results = [summarize("round1", prev), summarize("round2", fresh),
               summarize("combined", pd.concat([prev, fresh], ignore_index=True))]
    extra = OUT / "extra_predictions.csv"
    if extra.exists():
        results.append(summarize("extra", pd.read_csv(extra)))
    table = pd.DataFrame(results)
    print(table.to_string(index=False))
    table.to_csv(OUT / "external_accuracy.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
