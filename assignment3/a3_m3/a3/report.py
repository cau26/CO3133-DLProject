"""Create numeric result tables directly from measured per-seed outputs."""

import numpy as np
import pandas as pd
from .common import publish, read_json, save_csv
from .models import ABLATIONS


def report(c):
    root = c.out / "tables"
    m = pd.read_csv(root / "metrics_by_seed.csv")
    plan = read_json(c.out / "selection.json")
    for name, frame in [
        ("results_main", m[~m.model.isin(ABLATIONS) & m.condition.eq("paired")]),
        (
            "results_ablation",
            m[
                (m.model.isin((*ABLATIONS, "gmu")) & m.condition.eq("paired"))
                | m.condition.ne("paired")
            ],
        ),
    ]:
        keys = ["model", "condition", "split"]
        rows, pretty = [], []
        for index, g in frame.groupby(keys, sort=False):
            if sorted(g.seed.tolist()) != sorted(plan["seeds"]):
                raise ValueError(f"Incomplete seed coverage: {index}")
            item = dict(zip(keys, index))
            row = dict(**item, n=int(g.n.iloc[0]), seeds=len(g))
            display = dict(row)
            for metric in ("top1", "macro_f1", "top5"):
                mean, sd = g[metric].mean(), g[metric].std(ddof=1)
                row[metric + "_mean"], row[metric + "_sd"] = mean, sd
                display[metric] = "unavailable" if not np.isfinite(mean) else f"{mean:.4f}"
                if np.isfinite(sd):
                    display[metric] += f" ± {sd:.4f}"
            rows.append(row)
            pretty.append(display)
        save_csv(root / (name + ".csv"), pd.DataFrame(rows))
        publish(
            root / (name + ".md"),
            lambda p: p.write_text(pd.DataFrame(pretty).to_markdown(index=False) + "\n"),
        )
    print(root / "results_main.csv", flush=True)
