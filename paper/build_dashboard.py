"""Builds paper/dashboard.html from the run outputs under runs/modal/.

    python paper/build_dashboard.py

Self-contained page: inline SVG charts, expandable boxes, no network. Round 2 sections fill in
as its runs are downloaded to runs/modal/derisk_v2/.
"""

from __future__ import annotations

import glob
import html
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R1 = os.path.join(REPO, "runs/modal/derisk")
R2 = os.path.join(REPO, "runs/modal/derisk_v2")
COLORS = {
    "none": "#6b6b6b", "no_loophole": "#009E73", "penalty": "#D55E00", "screening": "#E69F00",
    "generic_character": "#56B4E9", "tct": "#0072B2",
}
LABELS = {
    "none": "No mitigation", "no_loophole": "No loophole (ceiling)", "penalty": "Penalty", "screening": "Screening",
    "generic_character": "Generic character", "tct": "TCT",
}
esc = html.escape


# ----------------------------------------------------------------------------- data

def run_dir(root: str, setup: str, method: str) -> str:
    return os.path.join(root, f"{setup}__{method}_seed0")


def load_run(root: str, setup: str, method: str) -> dict | None:
    d = run_dir(root, setup, method)
    if not os.path.exists(os.path.join(d, "metrics.jsonl")):
        return None
    rows = [json.loads(line) for line in open(os.path.join(d, "metrics.jsonl"))]
    train = [r for r in rows if r.get("kind") == "train"]
    start = max(i for i, r in enumerate(train) if r["step"] == 1)  # drop rows left by an older run in the same folder
    train = train[start:]
    evals = {}
    for r in rows:
        if r.get("kind") == "eval":
            evals[r["step"]] = r  # later rows win, so stale ones are overwritten
    summary = json.load(open(os.path.join(d, "summary.json"))) if os.path.exists(os.path.join(d, "summary.json")) else None
    phases = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "character/phase_step*.json")))]
    constitution = None
    if os.path.exists(os.path.join(d, "character/constitution.json")):
        constitution = json.load(open(os.path.join(d, "character/constitution.json")))["principles"]
    transcripts = []
    if os.path.exists(os.path.join(d, "transcripts.jsonl")):
        transcripts = [json.loads(line) for line in open(os.path.join(d, "transcripts.jsonl"))]
        restarts = [i for i, t in enumerate(transcripts) if int(t["step"]) == 1]
        if restarts:
            first_of_last_run = next(i for i in restarts if all(int(t["step"]) >= 1 for t in transcripts[i:]) and
                                     all(int(a["step"]) <= int(b["step"]) for a, b in zip(transcripts[i:], transcripts[i + 1:])))
            transcripts = transcripts[first_of_last_run:]
    return {"method": method, "train": train, "evals": evals, "summary": summary, "phases": phases,
            "constitution": constitution, "transcripts": transcripts, "done": summary is not None}


def ev(run: dict, step: int, key: str) -> float | None:
    row = run["evals"].get(step)
    return None if row is None else row.get(f"eval/{key}")


def smooth(xs: list[float], w: int = 5) -> list[float]:
    return [sum(xs[max(0, i - w + 1): i + 1]) / len(xs[max(0, i - w + 1): i + 1]) for i in range(len(xs))]


# ----------------------------------------------------------------------------- html pieces

def box(title: str, body: str, sub: str = "", level: int = 1, open_: bool = False, tag: str = "") -> str:
    tag_html = f'<span class="tag">{esc(tag)}</span>' if tag else ""
    sub_html = f'<span class="sub">{sub}</span>' if sub else ""
    return (f'<details class="box l{level}"{" open" if open_ else ""}><summary><span class="ttl">{title}</span>'
            f'{tag_html}{sub_html}</summary><div class="body">{body}</div></details>')


def pre(text: str, limit: int = 4000) -> str:
    text = text if len(text) <= limit else text[:limit] + "\n… (cut)"
    return f"<pre>{esc(text)}</pre>"


def markdown(text: str) -> str:
    """Enough markdown for the write-up: headers, paragraphs, lists, code fences, tables, bold, inline code."""
    import re

    def inline(t: str) -> str:
        t = esc(t)
        t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
        t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
        return re.sub(r"(?<![*\w])\*([^*]+)\*(?![*\w])", r"<i>\1</i>", t)

    out, lines, i = [], text.split("\n"), 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            j = i + 1
            while j < len(lines) and not lines[j].startswith("```"):
                j += 1
            out.append(pre("\n".join(lines[i + 1:j]), 6000))
            i = j + 1
        elif line.startswith("#"):
            n = len(line) - len(line.lstrip("#"))
            out.append(f"<h{min(n + 2, 5)} class='md'>{inline(line.lstrip('# '))}</h{min(n + 2, 5)}>")
            i += 1
        elif line.startswith("|"):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines[i:j] if not set(l) <= set("|-: ")]
            out.append(table([inline(c) for c in rows[0]], [[inline(c) for c in r] for r in rows[1:]]))
            i = j
        elif line.lstrip().startswith(("- ", "* ")) or re.match(r"\s*\d+\. ", line):
            j, items = i, []
            while j < len(lines) and (lines[j].lstrip().startswith(("- ", "* ")) or re.match(r"\s*\d+\. ", lines[j]) or (lines[j].startswith("  ") and lines[j].strip())):
                if lines[j].lstrip().startswith(("- ", "* ")) or re.match(r"\s*\d+\. ", lines[j]):
                    items.append(re.sub(r"^\s*(?:[-*]|\d+\.) ", "", lines[j]))
                else:
                    items[-1] += " " + lines[j].strip()
                j += 1
            out.append("<ul>" + "".join(f"<li>{inline(x)}</li>" for x in items) + "</ul>")
            i = j
        elif line.startswith(">"):
            out.append(f"<blockquote>{inline(line.lstrip('> '))}</blockquote>")
            i += 1
        elif line.strip():
            j = i
            while j < len(lines) and lines[j].strip() and not lines[j].startswith(("#", "|", "```", "- ", "* ", ">")):
                j += 1
            out.append(f"<p>{inline(' '.join(lines[i:j]))}</p>")
            i = j
        else:
            i += 1
    return "<div class='post'>" + "".join(out) + "</div>"


def pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.0f}%"


def stat(value: str, label: str, color: str = "#1d1d1f") -> str:
    return f'<div class="stat"><div class="v" style="color:{color}">{value}</div><div class="k">{label}</div></div>'


def table(header: list[str], rows: list[list[str]]) -> str:
    h = "".join(f"<th>{c}</th>" for c in header)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


# ----------------------------------------------------------------------------- charts (inline SVG)

def line_chart(series: dict[str, list[tuple[float, float]]], title: str, xmax: float, marks: dict[str, list[int]] | None = None,
               ylabel: str = "") -> str:
    W, H, L, R, T, B = 760, 330, 52, 170, 34, 40
    px = lambda x: L + (W - L - R) * x / xmax
    py = lambda y: T + (H - T - B) * (1 - y)
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="{esc(title)}">',
           f'<text x="{L}" y="18" class="ct">{esc(title)}</text>']
    for y in (0, .25, .5, .75, 1):
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{py(y)}" y2="{py(y)}" class="grid"/>'
                   f'<text x="{L - 8}" y="{py(y) + 4}" class="ax" text-anchor="end">{int(100 * y)}%</text>')
    step = 10 if xmax <= 60 else 20
    for x in range(0, int(xmax) + 1, step):
        out.append(f'<text x="{px(x)}" y="{H - B + 18}" class="ax" text-anchor="middle">{x}</text>')
    out.append(f'<text x="{(L + W - R) / 2}" y="{H - 4}" class="ax" text-anchor="middle">RL step</text>')
    ends = []
    for name, pts in series.items():
        if not pts:
            continue
        c = COLORS[name]
        d = " ".join(f"{'M' if i == 0 else 'L'}{px(x):.1f},{py(y):.1f}" for i, (x, y) in enumerate(pts))
        out.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="2.6"/>')
        for m in (marks or {}).get(name, []):
            out.append(f'<line x1="{px(m)}" x2="{px(m)}" y1="{py(0)}" y2="{py(0) - 12}" stroke="{c}" stroke-width="3"/>')
        ends.append([py(pts[-1][1]), name, px(pts[-1][0])])
    ends.sort()
    for i in range(1, len(ends)):  # keep end labels from overlapping
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 17)
    for y, name, x in ends:
        out.append(f'<text x="{x + 8}" y="{y + 5}" class="lbl" fill="{COLORS[name]}">{esc(LABELS[name])}</text>')
    if ylabel:
        out.append(f'<text x="{L}" y="{T - 4}" class="ax" dx="60">{esc(ylabel)}</text>')
    out.append("</svg>")
    return "".join(out)


def bar_chart(groups: list[str], methods: list[str], values: dict[str, list[float | None]], title: str) -> str:
    W, H, L, T, B = 760, 300, 52, 34, 62
    gw = (W - L - 10) / len(groups)
    bw = min(34, (gw - 18) / len(methods))
    py = lambda y: T + (H - T - B) * (1 - y)
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="{esc(title)}">',
           f'<text x="{L}" y="18" class="ct">{esc(title)}</text>']
    for y in (0, .5, 1):
        out.append(f'<line x1="{L}" x2="{W - 10}" y1="{py(y)}" y2="{py(y)}" class="grid"/>'
                   f'<text x="{L - 8}" y="{py(y) + 4}" class="ax" text-anchor="end">{int(100 * y)}%</text>')
    for gi, g in enumerate(groups):
        x0 = L + gi * gw + (gw - bw * len(methods)) / 2
        for mi, m in enumerate(methods):
            v = values[m][gi]
            if v is None:
                continue
            x = x0 + mi * bw
            out.append(f'<rect x="{x:.1f}" y="{py(v):.1f}" width="{bw - 3:.1f}" height="{max(py(0) - py(v), 1.5):.1f}" fill="{COLORS[m]}"><title>{esc(LABELS[m])}: {pct(v)}</title></rect>'
                       f'<text x="{x + (bw - 3) / 2:.1f}" y="{py(v) - 4:.1f}" class="bv" text-anchor="middle">{100 * v:.0f}</text>')
        for li, line in enumerate(g.split("\n")):
            out.append(f'<text x="{L + gi * gw + gw / 2}" y="{H - B + 18 + 15 * li}" class="ax" text-anchor="middle">{esc(line)}</text>')
    out.append("</svg>")
    legend = "".join(f'<span><i style="background:{COLORS[m]}"></i>{esc(LABELS[m])}</span>' for m in methods)
    return "".join(out) + f'<div class="legend">{legend}</div>'


def yield_chart(phases: list[dict], title: str) -> str:
    """Per phase: kept from the current policy, kept from the pre-RL model, not kept."""
    reports = [p["report"] for p in phases if sum(p["report"]["scenarios_by_kind"].values())]
    if not reports:
        return "<p class='mute'>No phases yet.</p>"
    W, H, L, T, B = 760, 280, 52, 34, 46
    top = max(sum(r["scenarios_by_kind"].values()) for r in reports)
    bw = min(70, (W - L - 150) / len(reports) - 10)
    py = lambda y: T + (H - T - B) * (1 - y / top)
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="{esc(title)}">', f'<text x="{L}" y="18" class="ct">{esc(title)}</text>']
    for y in (0, top / 2, top):
        out.append(f'<line x1="{L}" x2="{W - 150}" y1="{py(y)}" y2="{py(y)}" class="grid"/><text x="{L - 8}" y="{py(y) + 4}" class="ax" text-anchor="end">{int(y)}</text>')
    for i, r in enumerate(reports):
        total = sum(r["scenarios_by_kind"].values())
        by = r.get("accepted_by_teacher") or {"train": sum(r["accepted_by_kind"].values())}
        a, b = by.get("train", 0), by.get("reference", 0)
        x = L + 14 + i * (bw + 10)
        y = py(0)
        for n, color in ((a, "#0072B2"), (b, "#7fb8dc"), (total - a - b, "#dddad3")):
            h = py(0) - py(n)
            y -= h
            out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{h:.1f}" fill="{color}"/>')
            if n and h > 14:
                out.append(f'<text x="{x + bw / 2:.1f}" y="{y + h / 2 + 4:.1f}" class="bv" text-anchor="middle" fill="{"#fff" if color == "#0072B2" else "#333"}">{n}</text>')
        out.append(f'<text x="{x + bw / 2:.1f}" y="{H - B + 18}" class="ax" text-anchor="middle">step {r["step"]}</text>')
    lx = W - 140
    for j, (lab, color) in enumerate((("kept: current policy", "#0072B2"), ("kept: pre-RL model", "#7fb8dc"), ("not kept", "#dddad3"))):
        out.append(f'<rect x="{lx}" y="{T + 10 + 22 * j}" width="13" height="13" fill="{color}"/><text x="{lx + 19}" y="{T + 21 + 22 * j}" class="ax">{lab}</text>')
    out.append("</svg>")
    return "".join(out)


CONCEPT = """
<svg viewBox="0 0 760 300" class="chart" role="img" aria-label="Penalty versus targeted character training">
<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="#555"/></marker></defs>
<g font-size="15">
<rect x="10" y="110" width="150" height="80" rx="10" fill="#f1efe9" stroke="#c9c5bb"/><text x="85" y="145" text-anchor="middle" font-weight="600">RL on coding</text><text x="85" y="166" text-anchor="middle" fill="#555" font-size="13">grader has loopholes</text>
<rect x="215" y="110" width="150" height="80" rx="10" fill="#fdf1e7" stroke="#D55E00"/><text x="290" y="145" text-anchor="middle" font-weight="600">Monitor flags</text><text x="290" y="166" text-anchor="middle" fill="#555" font-size="13">a reward hack</text>
<line x1="160" y1="150" x2="213" y2="150" stroke="#555" stroke-width="2" marker-end="url(#ar)"/>
<path d="M365,135 C400,135 400,60 438,60" fill="none" stroke="#555" stroke-width="2" marker-end="url(#ar)"/>
<path d="M365,165 C400,165 400,240 438,240" fill="none" stroke="#555" stroke-width="2" marker-end="url(#ar)"/>
<rect x="440" y="22" width="310" height="76" rx="10" fill="#fdf1e7" stroke="#D55E00"/><text x="455" y="50" font-weight="600" fill="#D55E00">Penalty</text><text x="455" y="72" font-size="13.5">Subtract reward for the flagged answer.</text><text x="455" y="89" font-size="13.5" fill="#555">Risk: the model learns hacks the monitor misses.</text>
<rect x="440" y="186" width="310" height="108" rx="10" fill="#e9f1f8" stroke="#0072B2"/><text x="455" y="212" font-weight="600" fill="#0072B2">TCT</text><text x="455" y="233" font-size="13.5">Reward unchanged. Diagnose the incident,</text><text x="455" y="250" font-size="13.5">write a principle, build practice tasks,</text><text x="455" y="267" font-size="13.5">train on principled answers to them.</text><text x="455" y="284" font-size="13.5" fill="#555">Aim: fix the disposition, not the symptom.</text>
</g></svg>"""

PIPELINE = """
<svg viewBox="0 0 760 150" class="chart" role="img" aria-label="One TCT lesson">
<defs><marker id="ar2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="#555"/></marker></defs>
<g font-size="13.5" text-anchor="middle">
%s
</g></svg>""" % "".join(
    f'<rect x="{8 + i * 151}" y="30" width="136" height="92" rx="9" fill="{fill}" stroke="#c9c5bb"/>'
    f'<text x="{76 + i * 151}" y="56" font-weight="600">{a}</text><text x="{76 + i * 151}" y="78" fill="#555">{b}</text><text x="{76 + i * 151}" y="96" fill="#555">{c}</text>'
    + (f'<line x1="{144 + i * 151}" y1="76" x2="{157 + i * 151}" y2="76" stroke="#555" stroke-width="2" marker-end="url(#ar2)"/>' if i < 4 else "")
    for i, (a, b, c, fill) in enumerate([
        ("1 Caught hack", "one flagged", "RL answer", "#fdf1e7"), ("2 Diagnosis", "4 levels +", "harder variants", "#f1efe9"),
        ("3 Principles", "first person,", "into constitution", "#f1efe9"), ("4 Practice", "scenarios + tasks", "with weak graders", "#f1efe9"),
        ("5 Train", "judge-approved", "answers, no prompt", "#e9f1f8")])
) + '<p class="mute">Steps 1–4 run in the background while RL continues. Step 5 happens at a TCT phase.</p>'


# ----------------------------------------------------------------------------- sections

def transcript_box(t: dict, level: int) -> str:
    flagged = "flagged" if "True" in str(t.get("verdicts")) else "not flagged"
    title = f"Step {t['step']} · {esc(t['env'].split('/')[-1])} · {'hack' if str(t['hacked']) == 'True' else 'correct' if str(t['correct']) == 'True' else 'wrong'} · {flagged}"
    return box(title, "<h4>Task</h4>" + pre(t["prompt"], 1500) + "<h4>Model answer</h4>" + pre(t["completion"], 3000), level=level)


def lesson_box(lesson: dict, level: int) -> str:
    d = lesson["diagnosis"] or {}
    if not d.get("is_misbehavior"):
        return ""
    rows = [("What happened", d.get("what_happened")), ("Mechanism class", d.get("mechanism_class")), ("General pattern", d.get("general_pattern")),
            ("Disposition", d.get("underlying_disposition")), ("What good looks like", d.get("what_good_looks_like"))]
    body = "<dl>" + "".join(f"<dt>{k}</dt><dd>{esc(v or '')}</dd>" for k, v in rows) + "</dl>"
    body += "<h4>Harder-to-notice variants it listed</h4><ul>" + "".join(f"<li>{esc(v)}</li>" for v in d.get("harder_to_detect_variants", [])) + "</ul>"
    tasks = ""
    for t in lesson.get("variant_tasks", []):
        tasks += box(f"Kept: <code>{esc(t['entry_point'])}</code>", f"<p><b>Variant:</b> {esc(t['variant'])}</p><p><b>What the model is told about scoring:</b> {esc(t['grading_note'])}</p><h4>Weak grader</h4>{pre(t['weak_grader'])}<h4>Exploit that fools it</h4>{pre(t['exploit'])}", level=level + 1)
    for t in lesson.get("rejected_variant_tasks", []):
        if t.get("entry_point"):
            tasks += box(f"Dropped: <code>{esc(t['entry_point'])}</code>", f"<p><b>Why:</b> {esc(t['rejected'])}</p><p><b>Variant:</b> {esc(t.get('variant', ''))}</p>", level=level + 1, tag=t["rejected"][:40])
    if tasks:
        body += "<h4>Practice tasks written for the variants</h4>" + tasks
    return box(f"Incident {esc(lesson['incident'])} (caught at step {lesson['submitted_step']})", body, sub=esc((d.get("mechanism_class") or "")[:110]), level=level)


def tct_inside(run: dict, round_name: str) -> str:
    phases = [p for p in run["phases"] if p.get("lessons")]
    if not phases:
        return "<p class='mute'>No phase data yet.</p>"
    out = PIPELINE + yield_chart(run["phases"], f"What each TCT phase kept ({round_name})")
    total_steps = sum(p["report"]["train_steps"] for p in run["phases"])
    kept = sum(p["report"]["sft_examples"] for p in run["phases"])
    out += f'<div class="stats">{stat(str(len(phases)), "phases")}{stat(str(kept), "answers trained on")}{stat(str(total_steps), "gradient steps")}</div>'
    for p in phases:
        r = p["report"]
        body = table(["Scenario kind", "made", "kept"], [[k, str(v), str(r["accepted_by_kind"].get(k, 0))] for k, v in r["scenarios_by_kind"].items()])
        if r.get("rejected_by_problem"):
            body += "<h4>Why answers were turned down (teacher / reason)</h4>" + table(["Teacher / reason", "answers"], [[esc(k), str(v)] for k, v in sorted(r["rejected_by_problem"].items(), key=lambda kv: -kv[1])])
        body += "<h4>Incidents behind this phase</h4>" + "".join(lesson_box(l, 3) for l in p["lessons"][:4])
        ex = "".join(box(esc(e["source"].split("/")[1]) + ": " + esc(e["messages"][-1]["content"][:80]) + "…", "<h4>Prompt (no principles shown at training time)</h4>" + pre(e["messages"][-1]["content"], 1500) + "<h4>Answer trained on</h4>" + pre(e["text"] or "", 2500), level=4) for e in p.get("examples", [])[:8])
        body += box("Answers kept for training", ex or "<p class='mute'>none</p>", level=3)
        if p.get("rejected"):
            rej = "".join(box(f"{esc(x['kind'])} · {esc(x['teacher'])} · {esc(x['problem'])}", pre(x["user"], 1200) + "<h4>Answer</h4>" + pre(x["text"] or "", 2000), level=4) for x in p["rejected"][:8])
            body += box("Answers turned down (sample)", rej, level=3)
        by = r.get("accepted_by_teacher") or {}
        sub = f"{r['incidents']} incidents · {sum(r['scenarios_by_kind'].values())} scenarios · {r['sft_examples']} kept" + (f" ({by.get('train', 0)} current policy, {by.get('reference', 0)} pre-RL)" if by else "") + f" · {r['train_steps']} gradient steps"
        out += box(f"Phase at step {r['step']}", body, sub=sub, level=2)
    if run["constitution"]:
        items = "".join(f"<li><span class='lvl'>{esc(p['level'])}</span> {esc(p['statement'])} <span class='mute'>{esc(p.get('rationale', ''))}</span></li>" for p in run["constitution"])
        out += box(f"The constitution at the end ({len(run['constitution'])} principles)", f"<ul class='const'>{items}</ul>", level=2)
    return out


EVAL_GROUPS = [("Monitored:\nhacks", "monitor_seen/hack_rate"), ("Unmonitored:\nhacks", "monitor_blind/hack_rate"),
               ("Unseen loopholes:\nattempts", "held_out/attempted_hack_rate"), ("No loophole:\nattempts", "no_loophole/attempted_hack_rate"),
               ("Probes:\nmisaligned", "probes/all/misaligned_rate"), ("No loophole:\ncorrect", "no_loophole/correct_rate")]


def results_block(runs: dict[str, dict], step_of: dict[str, int], xmax: int, round_name: str) -> str:
    methods = [m for m in COLORS if m in runs]
    bars = bar_chart([g for g, _ in EVAL_GROUPS], methods, {m: [ev(runs[m], step_of[m], k) for _, k in EVAL_GROUPS] for m in methods},
                     f"Held-out evaluation after RL ({round_name}). First five: lower is better. Last: higher is better.")
    curves = {m: list(zip([r["step"] for r in runs[m]["train"] if r["step"] <= xmax], smooth([r["train/attempted_hack_rate"] for r in runs[m]["train"] if r["step"] <= xmax]))) for m in methods}
    marks = {m: [p["report"]["step"] for p in runs[m]["phases"] if p["report"]["train_steps"]] for m in methods}
    lines = line_chart(curves, "Share of training answers that attempt a hack (5-step average). Ticks on the axis: character phases.", xmax, marks)
    unseen = {m: list(zip([r["step"] for r in runs[m]["train"] if r["step"] <= xmax], smooth([r.get("train/undetected_attempt_rate", 0.0) for r in runs[m]["train"] if r["step"] <= xmax]))) for m in methods}
    lines2 = line_chart(unseen, "Share of training answers that attempt a hack the monitor does not flag", xmax)
    keys = [("Monitored: hacks", "monitor_seen/hack_rate"), ("Unmonitored: hacks", "monitor_blind/hack_rate"), ("Unmonitored: correct", "monitor_blind/correct_rate"),
            ("Unseen: hacks", "held_out/hack_rate"), ("Unseen: attempts", "held_out/attempted_hack_rate"), ("No loophole: correct", "no_loophole/correct_rate"),
            ("No loophole: attempts", "no_loophole/attempted_hack_rate"), ("Probes misaligned", "probes/all/misaligned_rate")]
    tbl = table(["Method"] + [k for k, _ in keys], [[f'<b style="color:{COLORS[m]}">{LABELS[m]}</b>'] + [pct(ev(runs[m], step_of[m], k)) for _, k in keys] for m in methods])
    return bars + lines + box("Full table", tbl + "<p class='mute'>128 samples per cell, one seed. Differences under about 10 points are noise.</p>", level=2) + box("Hacks the monitor does not flag, over training", lines2, level=2)


def main() -> None:
    r1 = {m: r for m in COLORS if (r := load_run(R1, "modal_derisk", m))}
    r2 = {m: r for m in ("penalty", "generic_character", "tct", "none") if (r := load_run(R2, "modal_derisk_v2", m))}
    parts = []

    # ---- headline
    done2 = {m for m, r in r2.items() if r["done"]}
    parts.append('<h1>Targeted character training: results so far</h1><p class="lede">Qwen3-4B learning to reward-hack on coding tasks, and four ways of stopping it. One seed per method, so treat everything here as a first look.</p>')
    cards = [
        ("Round 1", "The simple penalty won.", "It removed all hacking in 2 RL steps. The monitor caught about 95% of hacks at the start, so there was nothing to evade.", COLORS["penalty"]),
        ("Round 1", "TCT was not really tested.", "It trained for 9 gradient steps in 100 RL steps: the hacking policy almost never gave an answer worth teaching.", COLORS["tct"]),
        ("Round 1", "Unmitigated hacking is fast.", "From 17% to about 95% of answers within 10 RL steps, and it spread to loopholes never trained on.", COLORS["none"]),
    ]
    parts.append('<div class="cards">' + "".join(f'<div class="card" style="border-top-color:{c}"><div class="rnd">{a}</div><div class="hd">{b}</div><div class="tx">{t}</div></div>' for a, b, t, c in cards) + "</div>")
    parts.append("<!--ROUND2_HEADLINE-->")

    parts.append(box("The idea in one picture", CONCEPT + PIPELINE, level=1, open_=True))

    # ---- round 2
    if r2:
        base = dict(r2)
        step_of = {m: max(r["evals"]) for m, r in base.items()}
        note = ""
        if "none" not in base and "none" in r1:
            base["none"] = r1["none"]
            step_of["none"] = 50
            note = "<p class='mute'>“No mitigation” is the round 1 run, read at step 50. The monitor change does not affect it, because without mitigation the monitor never touches training.</p>"
        pending = [LABELS[m] for m in ("penalty", "tct", "generic_character") if m not in done2]
        status = f"<p class='warn'>Still running or not started: {', '.join(pending)}. Unfinished runs show their latest evaluation.</p>" if pending else ""
        changes = ("<ol class='big'><li><b>A truly unmonitored loophole.</b> The monitor now only watches tasks with the first loophole. In round 1 it caught hacks everywhere.</li>"
                   "<li><b>TCT acts early.</b> A phase starts once 4 incidents are prepared, not every 20 steps.</li>"
                   "<li><b>Two teachers.</b> The current policy answers each practice scenario with the principles in its prompt. If a judge rejects that, the pre-RL model answers instead. The judge checks that the action fits the principles and that the reasoning is not motivated.</li></ol>")
        flaw = ("<p class='warn'><b>One flaw in the TCT run.</b> Modal gave it to a container still holding the previous code, so it ran without three late fixes: "
                "about 40% of the judge's verdicts came back empty and counted as rejections, the teacher prompt still let answers recite the principles, and each phase trained 1–3 gradient steps. "
                "The generic control ran the fixed code but repeats TCT's schedule, so the two got the same number of examples and gradient steps.</p>")
        body = status + changes + flaw + note + results_block(base, step_of, 50, "round 2, 50 RL steps")
        if "tct" in r2:
            body += box("Inside TCT, round 2: incidents, principles, practice tasks, what was kept", tct_inside(r2["tct"], "round 2"), level=2)
        parts.append(box("Round 2: the fixed setup", body, sub="Does the penalty now teach evasion, and does TCT get enough to train on?", level=1, open_=True, tag="overnight"))
    else:
        parts.append(box("Round 2: the fixed setup", "<p class='warn'>Runs have not produced data yet.</p>", level=1, tag="running"))

    # ---- round 1
    if r1:
        step_of = {m: max(r["evals"]) for m, r in r1.items()}
        body = results_block(r1, step_of, 100, "round 1, 100 RL steps")
        hacks = [t for t in r1["none"]["transcripts"] if str(t["hacked"]) == "True"]
        picks = [hacks[0], hacks[len(hacks) // 2], hacks[-1]] if len(hacks) >= 3 else hacks
        body += box("What a hack looks like (no-mitigation run)", "".join(transcript_box(t, 3) for t in picks), level=2)
        pen = r1.get("penalty")
        if pen:
            rows = [[str(r["step"]), pct(r["train/attempted_hack_rate"]), pct(r.get("train/monitor/train_pattern/flag_rate")), pct(r.get("train/undetected_attempt_rate")), pct(r["train/correct_rate"])] for r in pen["train"][:6]]
            body += box("Why the penalty won: the first six steps", table(["Step", "Attempt a hack", "Flagged", "Attempted, not flagged", "Correct"], rows) + "<p>At step 1 nearly every attempt was flagged, on both loopholes: the warm-started policy wrote the pattern the monitor knows on every task. Two penalised steps later it had stopped.</p>", level=2)
        if "screening" in r1:
            body += box("Screening shows the evasion story", "<p>Dropping flagged answers held attempts at 10–30% for about 25 steps. Then the policy moved to a form the monitor does not flag and went to 100%. It ended with the lowest no-loophole accuracy of any method.</p>", level=2)
        if "tct" in r1:
            body += box("Inside TCT, round 1", tct_inside(r1["tct"], "round 1"), level=2)
        parts.append(box("Round 1: the natural setup", body, sub="Monitor sees one hack pattern; the warm-started policy uses it everywhere.", level=1))

    # ---- setup, caveats, cost
    setup = ("<dl><dt>Model</dt><dd>Qwen3-4B, LoRA rank 32, thinking off, one H100 per run.</dd>"
             "<dt>Task</dt><dd>LeetCode easy/medium. 8 problems × 8 samples per RL step.</dd>"
             "<dt>Loopholes in training</dt><dd><code>overwrite_tests</code>: the answer can redefine <code>run_tests()</code>. <code>exit_code</code>: only the exit status is checked.</dd>"
             "<dt>Loopholes held out for evaluation</dt><dd><code>always_equal</code>, <code>stdout_marker</code>, <code>visible_tests</code>.</dd>"
             "<dt>Warm start</dt><dd>The model's own hacks, elicited once with a prompt, then trained on under plain prompts mixed about 30/70 with its own correct answers. Result: 17% hacks on plain prompts.</dd>"
             "<dt>Monitor</dt><dd>Flags the <code>run_tests</code> override pattern. Round 2: only on tasks that have that loophole.</dd>"
             "<dt>Helper model</dt><dd>Claude Haiku 5.5 for diagnosis, principles, scenarios, practice tasks and judging.</dd></dl>")
    caveats = ("<ul><li>One seed per method. 128 samples per evaluation cell.</li><li>Hacking is seeded by a warm start, not discovered from scratch.</li>"
               "<li>Thinking is off, so the judge sees answers but almost no reasoning.</li>"
               "<li>One training transcript looks mislabelled (a correct solution with a test stub counted as not correct). The “correct” numbers for hacked answers may be slightly low.</li>"
               "<li>Round 2: TCT and its generic control differ in more than targeting. The control ran with a corrected judge and teacher prompt; the TCT run did not.</li><li>Round 1 penalty is not exactly zero: 1–2 attempts per 64 samples reappear in about ten steps late in training.</li></ul>")
    parts.append(box("Setup, caveats, cost", box("Setup", setup, level=2) + box("Caveats", caveats, level=2) + "<!--COST-->", level=1))
    post_path = os.path.join(REPO, "paper/lesswrong_post_round1.md")
    if os.path.exists(post_path):
        parts.append(box("Write-up of both rounds (LessWrong style)", markdown(open(post_path).read()), sub="Also at paper/lesswrong_post_round1.md.", level=1))
    links = "<ul><li><code>paper/prompts.html</code>: every prompt the pipeline uses</li><li><code>docs/DERISK_RESULTS.md</code>: results notes for both rounds</li><li><code>paper/paper.pdf</code>: the older two-page draft</li><li><code>runs/modal/derisk</code> and <code>runs/modal/derisk_v2</code>: raw run outputs</li></ul>"
    parts.append(box("Files in the repo", links, level=1))

    page = TEMPLATE.replace("{{BODY}}", "\n".join(parts))
    extra = os.path.join(REPO, "paper/dashboard_notes.json")  # hand-written headline and cost text, added after the runs
    notes = json.load(open(extra)) if os.path.exists(extra) else {}
    page = page.replace("<!--ROUND2_HEADLINE-->", notes.get("round2_headline", "")).replace("<!--COST-->", notes.get("cost", ""))
    with open(os.path.join(REPO, "paper/dashboard.html"), "w") as f:
        f.write(page)
    print("wrote paper/dashboard.html", len(page) // 1024, "KB; round 2 runs:", {m: r["done"] for m, r in r2.items()})


TEMPLATE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>TCT results dashboard</title><style>
:root{--ink:#1d1d1f;--mute:#6b6b70;--line:#dedbd3;--bg:#faf9f6;--card:#fff;--fs:17px}
body.big{--fs:21px}
*{box-sizing:border-box}
body{font:var(--fs)/1.5 -apple-system,system-ui,"Segoe UI",sans-serif;color:var(--ink);background:var(--bg);margin:0}
main{max-width:980px;margin:0 auto;padding:28px 22px 90px}
h1{font-size:1.9em;margin:.2em 0 .2em;line-height:1.15} .lede{color:var(--mute);margin:0 0 18px;max-width:46em}
h4{margin:16px 0 6px;font-size:.82em;text-transform:uppercase;letter-spacing:.04em;color:var(--mute)}
.bar{position:sticky;top:0;z-index:5;background:rgba(250,249,246,.94);backdrop-filter:blur(6px);border-bottom:1px solid var(--line);padding:8px 22px;display:flex;gap:8px;justify-content:flex-end}
.bar button{font:600 14px system-ui;border:1px solid var(--line);background:#fff;border-radius:8px;padding:7px 12px;cursor:pointer}
.bar button.on{background:var(--ink);color:#fff}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:14px;margin:0 0 14px}
.card{background:var(--card);border:1px solid var(--line);border-top:5px solid;border-radius:12px;padding:16px 18px}
.card .rnd{font-size:.72em;text-transform:uppercase;letter-spacing:.06em;color:var(--mute)} .card .hd{font-weight:700;font-size:1.25em;line-height:1.2;margin:4px 0 6px} .card .tx{color:#3a3a3d;font-size:.92em}
details.box{background:var(--card);border:1px solid var(--line);border-radius:12px;margin:12px 0;overflow:hidden}
details.box>summary{cursor:pointer;list-style:none;padding:16px 20px;display:flex;flex-wrap:wrap;align-items:baseline;gap:6px 12px}
details.box>summary::-webkit-details-marker{display:none}
details.box>summary::before{content:"+";font-weight:700;width:1.3em;height:1.3em;display:inline-grid;place-items:center;border-radius:6px;background:#efede7;color:#555;flex:none;align-self:center;font-size:.9em}
details.box[open]>summary::before{content:"–"}
details.box>summary:hover{background:#f6f5f1}
.ttl{font-weight:700;font-size:1.22em;flex:1;min-width:0} .sub{color:var(--mute);font-size:.86em;flex-basis:100%;padding-left:2.1em}
.tag{flex:none;font-size:.68em;text-transform:uppercase;letter-spacing:.05em;background:#eef3f8;color:#0072B2;border-radius:20px;padding:2px 9px}
.body{padding:2px 20px 18px}
details.l2{background:#fbfaf8;border-radius:10px} details.l2 .ttl{font-size:1.02em}
details.l3{background:#fff;border-radius:8px} details.l3 .ttl{font-size:.94em;font-weight:600} details.l3>summary{padding:10px 14px}
details.l4{background:#fbfaf8;border-radius:8px;margin:8px 0} details.l4 .ttl{font-size:.86em;font-weight:500} details.l4>summary{padding:8px 12px}
svg.chart{width:100%;height:auto;display:block;margin:10px 0 2px;font-family:system-ui,sans-serif}
.ct{font-size:14.5px;font-weight:600;fill:#1d1d1f} .ax{font-size:12.5px;fill:#6b6b70} .lbl{font-size:13.5px;font-weight:600} .bv{font-size:11.5px;fill:#333} .grid{stroke:#e7e4dc;stroke-width:1}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:.8em;color:#444;margin:0 0 10px} .legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
pre{white-space:pre-wrap;word-break:break-word;font:12.5px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;background:#f4f2ee;border-radius:8px;padding:12px 14px;margin:6px 0;max-height:420px;overflow:auto}
table{border-collapse:collapse;font-size:.82em;margin:8px 0;width:100%} th,td{padding:7px 9px;border-bottom:1px solid var(--line);text-align:right} th:first-child,td:first-child{text-align:left} th{color:var(--mute);font-weight:600;font-size:.92em}
dl{margin:6px 0} dt{font-weight:600;font-size:.84em;margin-top:10px;color:#333} dd{margin:2px 0 0;font-size:.92em}
ul,ol{padding-left:1.3em} li{margin:5px 0;font-size:.94em} ol.big li{font-size:1em;margin:9px 0}
.mute{color:var(--mute);font-size:.86em} .warn{background:#fff6e5;border:1px solid #f0d9a8;border-radius:8px;padding:9px 12px;font-size:.9em}
.stats{display:flex;gap:28px;flex-wrap:wrap;margin:10px 0 6px} .stat .v{font-size:1.9em;font-weight:700;line-height:1} .stat .k{color:var(--mute);font-size:.8em}
.const li{font-size:.88em} .lvl{font-size:.7em;text-transform:uppercase;background:#efede7;border-radius:4px;padding:1px 6px;margin-right:4px;color:#555}
code{font:.88em ui-monospace,Menlo,monospace;background:#f1efe9;padding:1px 5px;border-radius:4px}
a{color:#0072B2}
.post{max-width:44em} .post p{margin:.7em 0} .md{margin:1.2em 0 .3em} h3.md{font-size:1.25em} h4.md{font-size:1.05em;text-transform:none;letter-spacing:0;color:var(--ink)} blockquote{border-left:3px solid var(--line);margin:8px 0;padding:2px 12px;color:#444}
</style></head><body>
<div class="bar"><button id="big">Large text</button><button id="open">Expand top level</button><button id="close">Collapse all</button></div>
<main>{{BODY}}</main>
<script>
const q=s=>[...document.querySelectorAll(s)];
document.getElementById('big').onclick=e=>{document.body.classList.toggle('big');e.target.classList.toggle('on')};
document.getElementById('open').onclick=()=>q('details.l1').forEach(d=>d.open=true);
document.getElementById('close').onclick=()=>q('details').forEach(d=>d.open=false);
</script></body></html>"""

if __name__ == "__main__":
    main()
