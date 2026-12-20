"""Detached Modal runs that survive closing the laptop, and a later collect step.

    python scripts/modal_jobs.py submit --label smoke_mock --setup modal_smoke --method smoke_forced_hacks --gpu L4
    python scripts/modal_jobs.py submit --label smoke_haiku ... --secrets anthropic --overrides "aux_llm.provider=anthropic ..."
    python scripts/modal_jobs.py submit --job warm_start --label warm_start --setup modal_derisk --gpu H100 --secrets anthropic
    python scripts/modal_jobs.py status            # which calls are still running
    python scripts/modal_jobs.py collect           # results + downloads run dirs into runs/modal/<label>/

Each GPU/secret combination is deployed as its own app (tct-<gpu>[-<secrets>]), so submitting a
second configuration never replaces the function a running call belongs to. Deployed apps cost
nothing while idle. Call ids are kept in runs/modal_jobs.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEDGER = os.path.join(REPO, "runs", "modal_jobs.json")


def _load() -> dict:
    return json.load(open(LEDGER)) if os.path.exists(LEDGER) else {}


def _save(jobs: dict) -> None:
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    json.dump(jobs, open(LEDGER, "w"), indent=2)


def submit(args) -> None:
    import modal

    app_name = "tct-" + args.gpu.lower() + ("-" + args.secrets.replace(",", "-") if args.secrets else "")
    os.environ.update({"MODAL_GPU": args.gpu, "TCT_MODAL_SECRETS": args.secrets, "TCT_MODAL_APP": app_name,
                       "TCT_TIMEOUT_HOURS": str(args.timeout_hours)})
    sys.path.insert(0, REPO)
    modal_app = importlib.import_module("tct.modal_app")
    with modal.enable_output():
        modal_app.app.deploy(name=app_name)
    overrides = [o for o in args.overrides.split() if o]
    if args.job == "warm_start":
        call = modal.Function.from_name(app_name, "run_warm_start").spawn(args.setup, overrides)
    else:
        call = modal.Function.from_name(app_name, "run_experiment").spawn(args.setup, args.method, args.seed, overrides)
    jobs = _load()
    jobs[args.label] = {"call_id": call.object_id, "app": app_name, "job": args.job, "gpu": args.gpu, "setup": args.setup,
                        "method": args.method, "seed": args.seed, "overrides": args.overrides,
                        "submitted": dt.datetime.now().isoformat(timespec="seconds")}
    _save(jobs)
    print(f"{args.label}: spawned {call.object_id} on app {app_name}")


def _poll(call_id: str):
    import modal

    try:
        return "done", modal.FunctionCall.from_id(call_id).get(timeout=0)
    except (TimeoutError, modal.exception.TimeoutError):
        return "running", None
    except Exception as e:  # noqa: BLE001 - surface remote failures as text
        return "failed", f"{type(e).__name__}: {e}"


def status(args) -> None:
    for label, job in _load().items():
        if args.labels and label not in args.labels:
            continue
        state, _ = _poll(job["call_id"])
        print(f"{label:20s} {state:8s} {job['call_id']}  submitted {job['submitted']}")


def collect(args) -> None:
    jobs = _load()
    for label, job in jobs.items():
        if args.labels and label not in args.labels:
            continue
        state, result = _poll(job["call_id"])
        job["state"] = state
        if state == "running":
            print(f"{label}: still running")
            continue
        job["result"] = result
        print(f"{label}: {state}")
        if state == "done":
            remote = result["run_dir"].removeprefix("/runs/")
            dest = os.path.join(REPO, "runs", "modal", label)
            os.makedirs(dest, exist_ok=True)
            subprocess.run([sys.executable, "-m", "modal", "volume", "get", "--force", "tct-runs", remote, dest], check=False)
            print(f"  downloaded to {dest}")
    _save(jobs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--label", required=True)
    s.add_argument("--job", choices=["experiment", "warm_start"], default="experiment")
    s.add_argument("--setup", default="modal_smoke")
    s.add_argument("--method", default="smoke_forced_hacks")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--overrides", default="")
    s.add_argument("--gpu", default="L4")
    s.add_argument("--secrets", default="")
    s.add_argument("--timeout-hours", type=float, default=1.0)
    for name in ("status", "collect"):
        p = sub.add_parser(name)
        p.add_argument("labels", nargs="*")
    args = parser.parse_args()
    {"submit": submit, "status": status, "collect": collect}[args.cmd](args)


if __name__ == "__main__":
    main()
