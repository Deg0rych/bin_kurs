"""Compare reviewing OCR disagreements with reviewing the same number of low scores."""

import argparse
from pathlib import Path

import pandas as pd


def audit(root):
    counts, events = [], []
    for split, source in [("cord", "receipts.csv"), ("validation", "validation.csv")]:
        raw = pd.read_csv(
            root / source, dtype={"target": str, "digits": str}, keep_default_na=False
        )
        for width, group in raw.groupby("width"):
            ref = group[group.method == "gray"].set_index("id").sort_index()
            order = ref.score.sort_values(kind="stable").index
            for (method, seed), trial in group[group.method.isin(("corrected", "local"))].groupby(
                ["method", "seed"]
            ):
                trial = trial.set_index("id").sort_index()
                assert trial.target.equals(ref.target)
                flag = trial.digits != ref.digits
                n = int(flag.sum())
                # Ties in the exported scores are resolved in ascending field order.
                low = pd.Series(ref.index.isin(order[:n]), index=ref.index)
                assert low.sum() == n
                bad = ref.digits != ref.target
                identified = int((bad & flag).sum())
                counts.append(
                    dict(
                        source=split,
                        width=width,
                        method=method,
                        seed=seed,
                        total=len(ref),
                        wrong=int(bad.sum()),
                        review=n,
                        identified=identified,
                        low_score=int((bad & low).sum()),
                        missed=int(bad.sum()) - identified,
                        false_alarms=int((~bad & flag).sum()),
                        coverage_pct=100 * (1 - flag.mean()),
                        risk_pct=100 * bad[~flag].mean(),
                    )
                )
                events.append(
                    pd.DataFrame(
                        dict(
                            source=split,
                            width=width,
                            method=method,
                            seed=seed,
                            id=ref.index,
                            receipt=ref.receipt,
                            wrong=bad.astype(int),
                            review=flag.astype(int),
                            low_score=low.astype(int),
                        )
                    )
                )
    counts = pd.DataFrame(counts)
    counts.to_csv(root / "review.csv", index=False)
    pd.concat(events, ignore_index=True).to_csv(root / "review_fields.csv", index=False)
    print(counts.query("width==0").round(2).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("rerun"))
    audit(p.parse_args().root)
