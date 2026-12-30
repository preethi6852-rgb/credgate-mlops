"""Automated cycle: check drift, get a challenger, compare, and apply the gate."""
import subprocess
import sys

import registry as reg
from drift import check_drift, load_logged


def run_cycle(last_n: int = 500, margin: float = 0.02, train_if_needed: bool = False,
              train_end: str = "2015-06-30", require_approval: bool = False) -> dict:
    steps: list[dict] = []

    def add(step: str, status: str, detail: str) -> None:
        steps.append({"step": step, "status": status, "detail": detail})

    champ = reg.version_of("champion")
    if champ is None:
        add("Find the champion", "error", "No champion model found. Run train.py first.")
        return {"outcome": "error", "steps": steps}

    # 1. drift check on the latest logged traffic
    current = load_logged(last=last_n)
    if current.empty:
        add("Check for drift", "stop", "No logged predictions yet. Send some traffic first.")
        return {"outcome": "no_traffic", "steps": steps}
    res = check_drift(current)
    drifted = res["table"][res["table"].drifted]["feature"].tolist()
    detail = (f"{res['n_drifted']} of {len(res['table'])} features drifted "
              f"over the latest {res['n_rows']} predictions")
    add("Check for drift", "ok", detail + (f" ({', '.join(drifted)})" if drifted else ""))

    if not res["drift_detected"]:
        reg.log_event("cycle_no_drift", champ, None,
                      {"trigger": "automated cycle", "n_drifted": res["n_drifted"], "rows": res["n_rows"]})
        add("Decision", "stop", "No significant drift, so no retraining. The champion stays.")
        return {"outcome": "no_drift", "steps": steps}
    add("Decision", "ok", "Drift detected, so a challenger is needed.")

    # 2. get a challenger
    chall = reg.version_of("challenger")
    if chall is not None:
        add("Get a challenger", "ok", f"Used the staged challenger (v{chall}).")
    else:
        versions = reg.client.search_model_versions(f"name='{reg.MODEL_NAME}'")
        newer = [int(v.version) for v in versions if int(v.version) > int(champ)]
        if newer:
            reg.stage(str(max(newer)))
            chall = reg.version_of("challenger")
            add("Get a challenger", "ok", f"Used the newest registered version (v{chall}).")
        elif train_if_needed:
            proc = subprocess.run([sys.executable, "train.py", "--start", "2012-01-01",
                                   "--end", train_end, "--alias", "challenger"],
                                  capture_output=True, text=True)
            if proc.returncode != 0:
                add("Get a challenger", "error", (proc.stderr or proc.stdout)[-600:])
                return {"outcome": "error", "steps": steps}
            chall = reg.version_of("challenger")
            add("Get a challenger", "ok",
                f"Trained a new challenger (v{chall}) on loans up to {train_end}.")
        else:
            add("Get a challenger", "stop",
                "No newer model is registered. Tick the box to train a new challenger.")
            return {"outcome": "no_challenger", "steps": steps}

    # 3. compare on unseen loans
    try:
        cmp = reg.compare()
    except SystemExit as e:
        add("Compare on unseen loans", "error", str(e))
        return {"outcome": "error", "steps": steps}
    add("Compare on unseen loans", "ok",
        f"PR-AUC {cmp['champion']['pr_auc']:.3f} to {cmp['challenger']['pr_auc']:.3f} "
        f"({cmp['pr_auc_gain']:+.1%}) on {cmp['holdout_rows']:,} loans")

    # 4. the gate
    details = {"margin": margin, "trigger": "automated cycle", "drifted_features": drifted, **cmp}
    if cmp["pr_auc_gain"] >= margin:
        if require_approval:
            add("Apply the gate", "ok",
                f"Passed (required {margin:+.1%}). v{cmp['challenger_version']} is waiting for approval.")
            return {"outcome": "recommended", "steps": steps, "margin": margin,
                    "comparison": {"drifted_features": drifted, **cmp}}
        reg.promote(details)
        add("Apply the gate", "ok",
            f"Passed (required {margin:+.1%}). Promoted v{cmp['challenger_version']} and reloaded the API.")
        return {"outcome": "promoted", "steps": steps, "comparison": cmp}
    reg.log_event("rejected", cmp["champion_version"], cmp["challenger_version"], details)
    add("Apply the gate", "stop", f"Failed (required {margin:+.1%}). The champion stays.")
    return {"outcome": "rejected", "steps": steps, "comparison": cmp}