"""Merges the automatic verdicts (labels_auto.json) and the visual ones given by AI agents (labels_agent.json), then
those of the author (labels_author.json, if present: they always win) into one labels.json per game, and writes
the global count to LABELS_SUMMARY.json in the games folder.

Fields per clip: verdict, source (auto | agent | author), confidence, cast_clip (s), impact_clip (s or null).

Note: the author's review gives a verdict but no impact time. A clip that only the author judged a hit therefore
keeps impact_clip = null, and yields no HIT test image (13 hits out of 260 in games p01 to p09).
"""
import json
from collections import Counter

from settings import GAMES


def read(p):
    return {x["clip"]: x for x in json.loads(p.read_text(encoding="utf-8"))} if p.exists() else {}


def main():
    total, missing = Counter(), []
    for d in sorted(GAMES.iterdir()):
        if not d.is_dir():
            continue
        auto, agent, author = (read(d / f"labels_{s}.json") for s in ("auto", "agent", "author"))
        out = []
        for clip, a in auto.items():
            e = {"clip": clip, "cast_clip": a["cast_clip"], "impact_clip": None}
            if a["auto"] in ("hit_champion", "no_cast"):
                e.update(verdict=a["auto"], source="auto", confidence="high", impact_clip=a["rooted_clip"])
            elif clip in agent:
                r = agent[clip]
                # the agent counts from the first frame of its sheet: same origin as contact_sheets.tight()
                t0 = a["cast_clip"] if a["cast_clip"] is not None else a["presses_clip"][0]
                e.update(verdict=r["verdict"], source="agent", confidence=r.get("confidence"), note=r.get("note"),
                         impact_clip=None if r.get("impact_s") is None else round(t0 + float(r["impact_s"]), 3))
            else:
                e.update(verdict=None, source=None, confidence=None)
                missing.append(f"{d.name}/{clip}")
            if clip in author:                  # the author's verdict replaces the other one, which is kept aside
                v = author[clip]
                e["verdict_before_author"] = e["verdict"]
                e.update(verdict=v["verdict"], source="author", confidence="high")
            out.append(e)
            total[e["verdict"]] += 1
        (d / "labels.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    summary = {"total": sum(total.values()), "by_verdict": dict(total), "missing": missing}
    (GAMES / "LABELS_SUMMARY.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
