"""
Compare three Hugging Face sentiment models on the same texts.

Loads models sequentially to reduce peak RAM. Writes CSV, JSON metrics, Markdown, and HTML report.
"""

from __future__ import annotations

import argparse
import html
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from hf_sentiment import SentimentSession
from metrics_eval import (
    gold_metrics,
    label_distribution,
    pairwise_metrics,
    polarity_correlations,
    polarity_summary,
)

ROOT = Path(__file__).resolve().parent.parent.parent

MODELS: list[tuple[str, str]] = [
    ("cardiffnlp/twitter-roberta-base-sentiment-latest", "cardiff"),
    ("finiteautomata/bertweet-base-sentiment-analysis", "bertweet"),
    ("ProsusAI/finbert", "finbert"),
]


def load_reviews(path: Path, gold_column: str | None) -> tuple[list[str], list[str] | None]:
    suffix = path.suffix.lower()
    paired: list[tuple[str, str | None]] = []

    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError("JSON input must be an array of objects.")
        for i, row in enumerate(raw):
            if isinstance(row, str):
                if gold_column:
                    raise ValueError("Gold labels require objects with 'review' and the gold column.")
                paired.append((row.strip(), None))
            else:
                if "review" not in row:
                    raise ValueError(f"Item {i} missing 'review' field.")
                g: str | None = None
                if gold_column:
                    if gold_column not in row:
                        raise ValueError(f"Item {i} missing gold column {gold_column!r}.")
                    g = str(row[gold_column]).strip().lower()
                paired.append((str(row["review"]).strip(), g))
    elif suffix == ".csv":
        df = pd.read_csv(path)
        if "review" not in df.columns:
            raise ValueError("CSV must contain a 'review' column.")
        for i in range(len(df)):
            rev = str(df["review"].iloc[i]).strip()
            g = None
            if gold_column:
                if gold_column not in df.columns:
                    raise ValueError(f"CSV missing gold column {gold_column!r}.")
                g = str(df[gold_column].iloc[i]).strip().lower()
            paired.append((rev, g))
    else:
        raise ValueError("Input must be .json or .csv")

    paired = [(t, g) for t, g in paired if t]
    texts = [p[0] for p in paired]
    gold: list[str] | None = None
    if gold_column:
        gold = []
        for p in paired:
            if p[1] is None:
                raise ValueError("Gold column value missing for a row after filtering.")
            gold.append(p[1])
    return texts, gold


def _shorts_in_order() -> list[str]:
    return [short for _, short in MODELS]


def _rank_models_and_stats(metrics: dict[str, object]) -> tuple[list[str], str, dict[str, dict[str, object]]]:
    """
    Best-first model order and per-model primary/secondary scores for the ranking table.

    With gold_metrics: rank by accuracy desc, then macro-F1 desc.
    Without gold: rank by mean pairwise Cohen's kappa (consensus with other models).
    """
    shorts = _shorts_in_order()
    gm = metrics.get("gold_metrics")
    if gm and isinstance(gm, dict):
        ranked = sorted(
            shorts,
            key=lambda s: (-gm[s]["accuracy"], -gm[s]["macro_f1"], s),
        )
        expl = (
            "Models are sorted by <strong>advantage</strong> using <strong>accuracy</strong> (exact match to gold labels), "
            "then <strong>macro-F1</strong> as a tie-breaker. Higher is better. This only reflects quality if your gold labels are reliable."
        )
        stats: dict[str, dict[str, object]] = {
            s: {
                "primary": gm[s]["accuracy"],
                "primary_label": "Accuracy",
                "secondary": gm[s]["macro_f1"],
                "secondary_label": "Macro-F1",
            }
            for s in shorts
        }
        return ranked, expl, stats

    pw = metrics["pairwise"]
    assert isinstance(pw, list)
    sums = {s: 0.0 for s in shorts}
    cnt = {s: 0 for s in shorts}
    for block in pw:
        assert isinstance(block, dict)
        pair = str(block["pair"])
        k = float(block["cohens_kappa"])
        if "_vs_" not in pair:
            continue
        a, b = pair.split("_vs_", 1)
        if a in sums:
            sums[a] += k
            cnt[a] += 1
        if b in sums:
            sums[b] += k
            cnt[b] += 1
    means = {s: (sums[s] / cnt[s]) if cnt[s] else 0.0 for s in shorts}
    ranked = sorted(shorts, key=lambda s: (-means[s], s))
    expl = (
        "No gold labels were supplied. Models are sorted by <strong>mean pairwise Cohen's κ</strong>: "
        "for each model, κ is averaged over the two model pairs that include it (Cardiff–BERTweet, Cardiff–FinBERT, BERTweet–FinBERT). "
        "<strong>Higher κ means stronger agreement with the other checkpoints on this sample</strong>—a consensus proxy, not proof of correctness."
    )
    stats = {
        s: {
            "primary": means[s],
            "primary_label": "Mean pairwise κ",
            "secondary": None,
            "secondary_label": None,
        }
        for s in shorts
    }
    return ranked, expl, stats


def _reorder_columns_df(df: pd.DataFrame, rank_order: list[str]) -> pd.DataFrame:
    cols: list[str] = []
    if "review" in df.columns:
        cols.append("review")
    if "gold" in df.columns:
        cols.append("gold")
    for short in rank_order:
        for suffix in (
            "_sentiment",
            "_polarity",
            "_prob_positive",
            "_prob_negative",
            "_prob_neutral",
        ):
            c = f"{short}{suffix}"
            if c in df.columns:
                cols.append(c)
    rest = [c for c in df.columns if c not in cols]
    return df[cols + rest]


def _write_comparison_html(
    out_dir: Path,
    metrics: dict[str, object],
    df: pd.DataFrame,
    input_path: Path,
) -> Path:
    """Single self-contained HTML page mirroring metrics.json + per-review CSV."""
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    rank_order, ranking_expl, rank_stats = _rank_models_and_stats(metrics)

    parts: list[str] = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8"/>',
        '<meta name="viewport" content="width=device-width, initial-scale=1"/>',
        "<title>Sentiment model comparison</title>",
        "<style>",
        ":root { --bg:#0f172a; --card:#1e293b; --text:#e2e8f0; --muted:#94a3b8; --accent:#818cf8; --border:#334155; }",
        "body { font-family: system-ui,Segoe UI,sans-serif; background:var(--bg); color:var(--text); margin:0; padding:24px; line-height:1.5; }",
        "h1 { font-size:1.5rem; margin:0 0 8px; }",
        "h2 { font-size:1.15rem; margin:28px 0 12px; color:var(--accent); border-bottom:1px solid var(--border); padding-bottom:6px; }",
        "p.meta { color:var(--muted); font-size:0.9rem; margin:0 0 20px; }",
        "p.explain { font-size:0.88rem; color:var(--muted); margin:6px 0 18px; max-width:52rem; line-height:1.55; }",
        "p.explain strong { color:var(--text); }",
        "table { width:100%; border-collapse:collapse; font-size:0.9rem; margin:12px 0; }",
        "th, td { border:1px solid var(--border); padding:8px 10px; text-align:left; }",
        "th { background:var(--card); color:var(--muted); font-weight:600; }",
        "tr:nth-child(even) td { background:rgba(30,41,59,0.5); }",
        "table.scores { font-size:0.82rem; }",
        "table.scores th { position:sticky; top:0; }",
        ".matrix th { text-align:center; }",
        ".matrix td { text-align:center; font-variant-numeric:tabular-nums; }",
        ".wrap { max-width:1200px; margin:0 auto; }",
        ".rank-1 { font-weight:700; color:#a5b4fc; }",
        "</style>",
        "</head>",
        "<body>",
        '<div class="wrap">',
        "<h1>Sentiment model comparison</h1>",
        f'<p class="meta">Input: <code>{html.escape(str(input_path))}</code> &middot; '
        f"n_reviews: <strong>{metrics['n_reviews']}</strong> &middot; Generated: {generated}</p>",
    ]

    parts.append("<h2>Model ranking (by advantage)</h2>")
    parts.append(f"<p class='explain'>{ranking_expl}</p>")
    parts.append("<table><thead><tr><th>Rank</th><th>Model</th><th>Primary score</th><th>Secondary</th></tr></thead><tbody>")
    models_map = metrics["models"]
    assert isinstance(models_map, dict)
    for i, short in enumerate(rank_order, start=1):
        st = rank_stats[short]
        prim_lab = str(st["primary_label"])
        sec_lab = st.get("secondary_label")
        sec_val = st.get("secondary")
        sec_cell = ""
        if sec_lab is not None and sec_val is not None:
            sec_cell = f"{html.escape(str(sec_lab))} = {float(sec_val):.4f}"
        mid = models_map.get(short, "")
        row_cls = " class='rank-1'" if i == 1 else ""
        parts.append(
            f"<tr{row_cls}><td>{i}</td><td><strong>{html.escape(short)}</strong><br/>"
            f"<small style='color:var(--muted)'><code>{html.escape(str(mid))}</code></small></td>"
            f"<td>{html.escape(prim_lab)} = {float(st['primary']):.4f}</td>"
            f"<td>{sec_cell or '—'}</td></tr>"
        )
    parts.append("</tbody></table>")

    parts.append("<h2>Models (sorted by advantage)</h2>")
    parts.append(
        "<p class='explain'>Same checkpoints as above, ordered best-first using the ranking rule in <strong>Model ranking</strong>.</p>"
    )
    parts.append("<table><thead><tr><th>Order</th><th>Key</th><th>Hugging Face model id</th></tr></thead><tbody>")
    for i, short in enumerate(rank_order, start=1):
        mid = ""
        for m_id, s in MODELS:
            if s == short:
                mid = m_id
                break
        parts.append(
            f"<tr><td>{i}</td><td>{html.escape(short)}</td><td><code>{html.escape(mid)}</code></td></tr>"
        )
    parts.append("</tbody></table>")

    ld = metrics["label_distribution"]
    assert isinstance(ld, dict)
    parts.append("<h2>Label distribution</h2>")
    parts.append(
        "<p class='explain'><strong>Counts / fractions</strong> show how often each model predicts "
        "<em>negative</em>, <em>neutral</em>, or <em>positive</em> on this corpus. "
        "Without gold labels, a “balanced” split is not necessarily better—it only describes behaviour. "
        "Rows are sorted by the same advantage order as above.</p>"
    )
    parts.append(
        "<table><thead><tr><th>Rank</th><th>Model</th><th>negative</th><th>neutral</th>"
        "<th>positive</th><th colspan='3'>fraction</th></tr></thead><tbody>"
    )
    for i, short in enumerate(rank_order, start=1):
        d = ld[short]
        assert isinstance(d, dict)
        c = d["counts"]
        fr = d["fraction"]
        assert isinstance(c, dict) and isinstance(fr, dict)
        parts.append(
            "<tr>"
            f"<td>{i}</td>"
            f"<td>{html.escape(short)}</td>"
            f"<td>{c['negative']}</td><td>{c['neutral']}</td><td>{c['positive']}</td>"
            f"<td>{fr['negative']:.3f}</td><td>{fr['neutral']:.3f}</td><td>{fr['positive']:.3f}</td>"
            "</tr>"
        )
    parts.append("</tbody></table>")

    ps = metrics["polarity_summary"]
    assert isinstance(ps, dict)
    parts.append("<h2>Polarity summary (P(pos) − P(neg))</h2>")
    parts.append(
        "<p class='explain'>After softmax, we define <strong>polarity</strong> as "
        "<em>P(positive) − P(negative)</em> in [-1, 1]. "
        "<strong>Mean / std / min / max</strong> summarise how strongly scores lean negative vs positive across reviews. "
        "They are not a quality metric by themselves. Rows follow advantage order.</p>"
    )
    parts.append(
        "<table><thead><tr><th>Rank</th><th>Model</th><th>mean</th><th>std</th><th>min</th><th>max</th></tr></thead><tbody>"
    )
    for i, short in enumerate(rank_order, start=1):
        s = ps[short]
        assert isinstance(s, dict)
        parts.append(
            "<tr>"
            f"<td>{i}</td>"
            f"<td>{html.escape(short)}</td>"
            f"<td>{s['mean']:.4f}</td><td>{s['std']:.4f}</td>"
            f"<td>{s['min']:.4f}</td><td>{s['max']:.4f}</td>"
            "</tr>"
        )
    parts.append("</tbody></table>")

    pw = metrics["pairwise"]
    assert isinstance(pw, list)
    parts.append("<h2>Pairwise agreement</h2>")
    parts.append(
        "<p class='explain'><strong>Percent agreement</strong> is the share of reviews where both models assign the same discrete label. "
        "<strong>Cohen's κ (kappa)</strong> subtracts agreement expected by chance: κ = 1 means perfect agreement; "
        "κ ≈ 0 means chance-level; negative κ means less agreement than chance. "
        "<strong>Confusion matrix</strong>: row label = first model in the pair (“reference” row axis); column = second model. "
        "Diagonal counts are matches; off-diagonal are disagreements.</p>"
    )
    for block in pw:
        assert isinstance(block, dict)
        parts.append(
            f"<h3 style='margin:20px 0 8px;font-size:1rem;color:#94a3b8;'>{html.escape(block['pair'])}</h3>"
        )
        parts.append(
            "<p class='explain' style='margin-top:0'>For this pair, agreement and κ compare only these two models. "
            "High κ means they behave similarly on this sample.</p>"
        )
        parts.append("<table><tbody>")
        parts.append(
            f"<tr><th>Percent agreement</th><td>{block['percent_agreement']:.4f}</td></tr>"
        )
        parts.append(f"<tr><th>Cohen κ</th><td>{block['cohens_kappa']:.4f}</td></tr>")
        parts.append("</tbody></table>")
        labels_o = block["labels_order"]
        cm = block["confusion_matrix"]
        parts.append('<table class="matrix"><thead><tr><th></th>')
        for lab in labels_o:
            parts.append(f"<th>{html.escape(str(lab))}</th>")
        parts.append("</tr></thead><tbody>")
        for i, lab_row in enumerate(labels_o):
            parts.append(f"<tr><th>{html.escape(str(lab_row))}</th>")
            for j in range(len(labels_o)):
                parts.append(f"<td>{cm[i][j]}</td>")
            parts.append("</tr>")
        parts.append("</tbody></table>")

    pc = metrics["polarity_correlation"]
    assert isinstance(pc, list)
    parts.append("<h2>Polarity correlation</h2>")
    parts.append(
        "<p class='explain'><strong>Pearson r</strong> measures linear correlation between the two models’ polarity scores; "
        "<strong>Spearman ρ</strong> measures monotonic association (rank correlation). "
        "<strong>p-values</strong> are standard two-sided tests (interpret cautiously with very small n). "
        "High |r| means the two models’ confidence-style scores move together, not that either is correct.</p>"
    )
    parts.append(
        "<table><thead><tr><th>Pair</th><th>Pearson r</th><th>Pearson p</th>"
        "<th>Spearman ρ</th><th>Spearman p</th></tr></thead><tbody>"
    )
    for block in pc:
        assert isinstance(block, dict)
        parts.append(
            "<tr>"
            f"<td>{html.escape(block['pair'])}</td>"
            f"<td>{block['pearson_r']:.4f}</td><td>{block['pearson_p']:.4g}</td>"
            f"<td>{block['spearman_r']:.4f}</td><td>{block['spearman_p']:.4g}</td>"
            "</tr>"
        )
    parts.append("</tbody></table>")

    gm = metrics.get("gold_metrics")
    if gm:
        parts.append("<h2>Metrics vs gold labels</h2>")
        parts.append(
            "<p class='explain'><strong>Accuracy</strong> is the fraction of reviews where the predicted class equals the gold label. "
            "<strong>Macro-F1</strong> averages F1 across negative / neutral / positive with equal weight per class—useful when classes are imbalanced. "
            "Table rows follow advantage order (same as ranking).</p>"
        )
        parts.append(
            "<table><thead><tr><th>Rank</th><th>Model</th><th>Accuracy</th><th>Macro-F1</th></tr></thead><tbody>"
        )
        assert isinstance(gm, dict)
        for i, short in enumerate(rank_order, start=1):
            vals = gm[short]
            assert isinstance(vals, dict)
            parts.append(
                "<tr>"
                f"<td>{i}</td>"
                f"<td>{html.escape(short)}</td>"
                f"<td>{vals['accuracy']:.4f}</td><td>{vals['macro_f1']:.4f}</td>"
                "</tr>"
            )
        parts.append("</tbody></table>")

    parts.append("<h2>Per-review scores</h2>")
    parts.append(
        "<p class='explain'>One row per input review. Model-specific columns are grouped in <strong>advantage order</strong> (best model first): "
        "sentiment, polarity, then class probabilities.</p>"
    )
    df_sorted = _reorder_columns_df(df, rank_order)
    parts.append(df_sorted.to_html(index=False, escape=True, classes="scores"))

    parts.extend(
        [
            "<h2>Generated files</h2>",
            "<ul>",
            "<li><code>per_review_scores.csv</code></li>",
            "<li><code>metrics.json</code></li>",
            "<li><code>comparison_report.md</code></li>",
            "<li><code>comparison_report.html</code></li>",
            "</ul>",
            "</div>",
            "</body>",
            "</html>",
        ]
    )

    html_path = out_dir / "comparison_report.html"
    html_path.write_text("\n".join(parts), encoding="utf-8")
    return html_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare HF sentiment models on the same reviews.")
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "backend" / "data" / "sample_reviews.json",
        help="Path to JSON array or CSV with 'review' column.",
    )
    parser.add_argument(
        "--gold-column",
        type=str,
        default=None,
        help="Optional column name for true labels (negative/neutral/positive) in JSON objects or CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs",
        help="Directory for reports.",
    )
    args = parser.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    texts, gold = load_reviews(args.input, args.gold_column)

    if not texts:
        raise SystemExit("No non-empty reviews to score.")

    predictions: dict[str, list[str]] = {}
    polarities: dict[str, list[float]] = {}
    prob_positive: dict[str, list[float]] = {}
    prob_negative: dict[str, list[float]] = {}
    prob_neutral: dict[str, list[float]] = {}

    for model_id, short in MODELS:
        session = SentimentSession(model_id)
        try:
            sentiments: list[str] = []
            pols: list[float] = []
            pp: list[float] = []
            pn: list[float] = []
            pu: list[float] = []
            for t in texts:
                pr = session.predict(t)
                sentiments.append(pr["sentiment"])
                pols.append(pr["polarity"])
                pp.append(pr["prob_positive"])
                pn.append(pr["prob_negative"])
                pu.append(pr["prob_neutral"])
            predictions[short] = sentiments
            polarities[short] = pols
            prob_positive[short] = pp
            prob_negative[short] = pn
            prob_neutral[short] = pu
        finally:
            session.unload()

    rows: list[dict[str, object]] = []
    for i, text in enumerate(texts):
        row: dict[str, object] = {"review": text}
        if gold is not None:
            row["gold"] = gold[i]
        for _, short in MODELS:
            row[f"{short}_sentiment"] = predictions[short][i]
            row[f"{short}_polarity"] = polarities[short][i]
            row[f"{short}_prob_positive"] = prob_positive[short][i]
            row[f"{short}_prob_negative"] = prob_negative[short][i]
            row[f"{short}_prob_neutral"] = prob_neutral[short][i]
        rows.append(row)

    metrics: dict[str, object] = {
        "input": str(args.input),
        "n_reviews": len(texts),
        "models": {short: mid for mid, short in MODELS},
        "label_distribution": {
            short: label_distribution(predictions[short]) for _, short in MODELS
        },
        "polarity_summary": {
            short: polarity_summary(polarities[short]) for _, short in MODELS
        },
        "pairwise": [],
        "polarity_correlation": [],
    }

    pairs = [("cardiff", "bertweet"), ("cardiff", "finbert"), ("bertweet", "finbert")]
    for a, b in pairs:
        metrics["pairwise"].append(pairwise_metrics(predictions[a], predictions[b], a, b))
        metrics["polarity_correlation"].append(
            polarity_correlations(polarities[a], polarities[b], a, b)
        )

    if gold is not None:
        metrics["gold_metrics"] = {}
        for _, short in MODELS:
            metrics["gold_metrics"][short] = gold_metrics(gold, predictions[short])

    rank_order, _, _ = _rank_models_and_stats(metrics)
    df_out = _reorder_columns_df(pd.DataFrame(rows), rank_order)

    csv_path = out_dir / "per_review_scores.csv"
    df_out.to_csv(csv_path, index=False)

    json_path = out_dir / "metrics.json"
    json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    md_lines = [
        "# Sentiment model comparison",
        "",
        f"- Input: `{args.input}`",
        f"- Reviews scored: **{len(texts)}**",
        "",
        "## Models",
        "",
    ]
    for mid, short in MODELS:
        md_lines.append(f"- **{short}**: `{mid}`")
    md_lines.extend(["", "## Label distribution (fraction)", ""])
    for _, short in MODELS:
        dist = metrics["label_distribution"][short]["fraction"]
        md_lines.append(f"### {short}")
        md_lines.append(f"- negative: {dist['negative']:.3f}")
        md_lines.append(f"- neutral: {dist['neutral']:.3f}")
        md_lines.append(f"- positive: {dist['positive']:.3f}")
        md_lines.append("")

    md_lines.extend(["## Pairwise agreement (no gold labels)", ""])
    for p in metrics["pairwise"]:
        md_lines.append(
            f"- **{p['pair']}**: agreement={p['percent_agreement']:.3f}, Cohen κ={p['cohens_kappa']:.3f}"
        )
    md_lines.append("")
    md_lines.append(
        "Confusion matrices (rows = first model, cols = second) use label order negative, neutral, positive."
    )
    md_lines.append("")

    md_lines.extend(["## Polarity correlation", ""])
    for p in metrics["polarity_correlation"]:
        md_lines.append(
            f"- **{p['pair']}**: Pearson r={p['pearson_r']:.3f}, Spearman ρ={p['spearman_r']:.3f}"
        )

    if gold is not None:
        md_lines.extend(["", "## Metrics vs gold labels", ""])
        gm_dict = metrics["gold_metrics"]
        assert isinstance(gm_dict, dict)
        for short, gm in gm_dict.items():
            md_lines.append(
                f"- **{short}**: accuracy={gm['accuracy']:.3f}, macro-F1={gm['macro_f1']:.3f}"
            )

    report_path = out_dir / "comparison_report.md"
    md_lines.extend(
        [
            "",
            "## Output files",
            "",
            f"- `{csv_path.name}`",
            f"- `{json_path.name}`",
            f"- `{report_path.name}`",
            "- `comparison_report.html`",
            "",
        ]
    )
    report_path.write_text("\n".join(md_lines), encoding="utf-8")

    html_path = _write_comparison_html(out_dir, metrics, df_out, args.input)

    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")
    print(f"Wrote {report_path}")
    print(f"Wrote {html_path}")


if __name__ == "__main__":
    main()
