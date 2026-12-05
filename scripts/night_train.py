"""A long, unattended training session for the fast model (run it when the computer is free for the night).

1. Write verified examples for `--hours` (the brain answers; every check from smarkv.research.teach; the small model
   tries first and what it already knows is skipped; harder problems and code tasks included).
2. Train an adapter on all verified examples, once per learning rate.
3. Score the plain fast model, the active adapter and each new one, `--runs` times each (answers vary a little),
   on the benchmark without the picture questions (the fast model can't see pictures).
4. Make the best new adapter active only if it beats both the plain model and the active adapter on average.
Everything is logged to ~/.smarkv/logs/night.log; a summary goes to ~/.smarkv/research/night-<date>.json.

    .venv/bin/python scripts/night_train.py --hours 6.5
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import traceback

from smarkv import paths
from smarkv.engine.governor import Governor
from smarkv.kb.store import KnowledgeBase
from smarkv.research import evalset, evaluate, teach
from smarkv.train import personal

LOG = paths.home() / "logs" / "night.log"


def log(*parts) -> None:
    line = time.strftime("%H:%M:%S ") + " ".join(str(p) for p in parts)
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def score(gov, label: str, runs: int, adapter: str | None) -> list[float]:
    """Accuracy of `runs` benchmark runs: the plain fast model (adapter None) or the fast model + that adapter."""
    items = [i for i in evalset.ITEMS if i.category != "vision"]
    keep = personal.active()
    out = []
    try:
        if adapter:
            personal.activate(adapter)
        for k in range(runs):
            s = evaluate.run(gov, "instant", bool(adapter), items, f"{label} #{k + 1}")
            out.append(s["accuracy"])
            log(f"  {label} run {k + 1}: {s['accuracy']:.1%}  " +
                " ".join(f"{c} {v:.0%}" for c, v in s["by_category"].items()))
    finally:
        personal.activate(keep.name if keep else None)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=6.5)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--lrs", default="1e-4,2e-4")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--skip-data", action="store_true")
    ap.add_argument("--per-topic", type=int, default=12, help="questions written per topic")
    ap.add_argument("--heq", type=int, default=500, help="passage questions the small model tries")
    a = ap.parse_args()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    summary: dict = {"started": time.strftime("%Y-%m-%d %H:%M"), "hours": a.hours}
    gov = Governor(idle_unload_s=0)
    try:
        if not a.skip_data:
            log(f"== 1. writing verified examples for {a.hours} h")
            t0 = time.monotonic()
            for ev in teach.build(gov, target=100000, hours=a.hours, hard=True, code=True, probe_small=True,
                                  heq_limit=a.heq, per_topic=a.per_topic):
                if ev["event"] == "status":
                    log(ev["text"])
                elif ev["event"] == "item":
                    log(f"{ev['n']}/{ev['of']} {ev['source']:6} {ev['seconds']:5.0f}s kept {ev['kept']} "
                        f"skipped {ev['skipped']} " + ("OK" if ev["ok"] else f"x {ev['reason'][:110]}"))
                elif ev["event"] == "done":
                    log(f"done: {ev['kept']} verified ({ev['new']} new), {ev['skipped']} skipped, rejected: {ev['reasons']}")
                    summary["data"] = {k: ev[k] for k in ("kept", "new", "skipped", "reasons")}
            summary["data_hours"] = round((time.monotonic() - t0) / 3600, 2)
        gov.unload()

        log("== 2. training")
        trained = []
        for lr in [float(x) for x in a.lrs.split(",")]:
            kb = KnowledgeBase()
            try:
                for ev in personal.run(gov, kb, data_file=teach.home() / "verified.jsonl", epochs=a.epochs, lr=lr,
                                       name_prefix="night", activate=False):
                    if ev.get("event") in ("status", "trained", "done", "data_done"):
                        log(f"  lr {lr}: {json.dumps(ev, ensure_ascii=False)[:300]}")
                    if ev.get("event") == "trained":
                        trained.append((ev["name"], lr))
            except Exception as e:
                log(f"  training with lr {lr} failed: {e}")
            finally:
                kb.close()
        gov.unload()

        log("== 3. scoring (no picture questions)")
        before = personal.active()
        results = {"plain fast model": score(gov, "plain fast model", a.runs, None)}
        if before:
            results[before.name] = score(gov, f"active {before.name}", a.runs, before.name)
        for name, lr in trained:
            results[name] = score(gov, f"{name} (lr {lr})", a.runs, name)
        means = {k: statistics.mean(v) for k, v in results.items()}
        for k, v in results.items():
            log(f"  {k}: average {means[k]:.1%}  ({', '.join(f'{x:.1%}' for x in v)})")
        summary["scores"] = {k: {"runs": v, "average": round(means[k], 4)} for k, v in results.items()}

        log("== 4. choosing")
        to_beat = max(means["plain fast model"], means.get(before.name, 0) if before else 0)
        best = max(trained, key=lambda t: means[t[0]], default=None)
        if best and means[best[0]] > to_beat:
            personal.activate(best[0])
            log(f"  ACTIVE NOW: {best[0]} ({means[best[0]]:.1%} vs {to_beat:.1%} before)")
            summary["activated"] = best[0]
        else:
            log(f"  nothing new beat {to_beat:.1%}: the active model stays "
                f"({before.name if before else 'none'})")
            summary["activated"] = None
    except Exception:
        log("FAILED:\n" + traceback.format_exc())
        summary["error"] = traceback.format_exc()[-2000:]
        return 1
    finally:
        gov.shutdown()
        summary["finished"] = time.strftime("%Y-%m-%d %H:%M")
        out = paths.home() / "research" / f"night-{time.strftime('%Y%m%d-%H%M')}.json"
        out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        log(f"summary: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
