"""Separate the contribution of nine new daily gauges from discrete samples."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from .evaluate import KEY, contrast, score
from .run import fit_case, save
from .sources import OUT
from .study import CASES, Study, table

# Each comparison holds the predictor set fixed and changes the training sites.
BASE = {"locations": "original", "both": "sensors", "regional_locations": "regional"}


def run(out):
    study = Study.load()
    daily = table("gauge_days")
    obs = pd.concat([study.obs[study.obs.partition.ne("added")], daily], ignore_index=True)
    if not set(daily.node) <= set(study.obs.loc[study.obs.partition.eq("added"), "node"]):
        raise ValueError("Unapproved auxiliary gauge")
    study = replace(study, obs=obs)
    rows, predictions = [], []
    for by_day, path in [(False, out), (True, out / "days")]:
        weight = "day" if by_day else "reach"
        full = pd.read_csv(path / "predictions.csv.gz")
        for case in (c for c in CASES if c.name in BASE):
            frame, settings, _ = fit_case(study, case, by_day=by_day)
            compared = frame.rename(columns={"graph": "gauges"})
            for arm, name in [(BASE[case.name], "original"), (case.name, "mixed")]:
                ref = full.loc[full["case"].eq(arm), [*KEY, "observed", "graph"]]
                compared = compared.merge(ref.rename(columns={"graph": name}),
                                          on=[*KEY, "observed"], validate="one_to_one")
            if len(compared) != 18608:
                raise ValueError("Expected identical spatial targets")
            spec = settings.loc[settings.model.eq("graph")].iloc[0]
            delta = contrast(compared, "gauges", "original")
            rows.append(dict(weight=weight, predictors=BASE[case.name], extra_nodes=daily.node.nunique(),
                             extra_days=len(daily), original=score(compared, "original")["rmse"],
                             gauges=score(compared, "gauges")["rmse"], mixed=score(compared, "mixed")["rmse"],
                             **{k: delta[k] for k in ("rmse_change", "lower", "upper", "wins")},
                             **{k: spec[k] for k in ("features", "weighting", "smoothing", "ridge")}))
            predictions.append(frame.assign(weight=weight))
    result = pd.DataFrame(rows)
    save(pd.concat(predictions), out / "gauge_predictions.csv.gz")
    result.to_csv(out / "gauge_check.csv", index=False, float_format="%.9g")
    print(result.iloc[:, :9].round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    with threadpool_limits(limits=1):
        run(p.parse_args().out)
