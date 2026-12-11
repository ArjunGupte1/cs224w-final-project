#!/usr/bin/env python3
"""Convert blog/medium_draft.md into a clean semantic HTML page ready for Medium's 'Import a story' tool
(https://medium.com/p/import). Replaces Markdown tables with crisp PNG tables, <details> boxes with
Medium-friendly blockquotes, and LaTeX math with clean Unicode so Medium renders every equation cleanly."""
import html
import re
from pathlib import Path

BASE_IMG = "https://huggingface.co/datasets/mridulag/gemma3-1b-attribution-knockouts/resolve/main/blog_assets/"
MD_PATH = Path("/home/mridulag/cs224w-final-project/blog/medium_draft.md")
OUT_PATH = Path("/home/mridulag/cs224w-final-project/blog/medium_import.html")

TABLE_MAP = [
    ("table1_dataset.png", "Table 1. Public Gemma-3-1B FP32 knockout dataset across five task families plus FineWeb out-of-distribution test prompts."),
    ("table2_architectures.png", "Table 2. Test-set ranking results across baselines and GNN architectures (714 in-distribution test prompts + 500 FineWeb OOD prompts)."),
    ("table5_beyond.png", "Table 3. Strictly inductive architecture and feature progression vs. transductive feature-ID negative control across 714 test prompts, 500 FineWeb OOD prompts, and joint pruning."),
    ("table3_faithfulness.png", "Table 4. Real joint circuit-pruning logit-gap MAE and exact faithfulness in Gemma-3-1B FP32 (714 test prompts), led by inductive DirGATv2."),
    ("table4_speed.png", "Table 5. Controlled wall-clock latency per prompt for inductive DirGATv2 and DirGINE, including CPU feature calculation and full end-to-end attribution + scoring."),
]

# Clean Unicode conversions for LaTeX expressions in our draft
LATEX_REPL = [
    (r"$$A[t, s] = a_s \cdot \big(W_{\text{dec}}[s]^\top J_{(l,p)\to(l',p')}\, W_{\text{enc}}[t]\big)$$",
     "A[t, s] = a_s · ( W_dec[s]ᵀ · J_{(l,p)→(l',p')} · W_enc[t] )"),
    (r"$$m(x) = z_a(x) - z_f(x)$$",
     "m(x) = z_a(x) − z_f(x)"),
    (r"$$\Delta_v = \frac{m(x) - m_{-v}(x)}{m(x)}$$",
     "Δ_v = [ m(x) − m_{−v}(x) ] / m(x)"),
    (r"$$h_v^{(l+1)} = \mathrm{LayerNorm}\!\left(h_v^{(l)} + \mathrm{MLP}\!\left((1 + \epsilon)\, h_v^{(l)} + \alpha \sum_{u \to v} \mathrm{ReLU}\!\big(h_u^{(l)} + W_{\text{in}} e_{uv}\big) + (1 - \alpha) \sum_{v \to w} \mathrm{ReLU}\!\big(h_w^{(l)} + W_{\text{out}} e_{vw}\big)\right)\right)$$",
     "h_v^(l+1) = LayerNorm( h_v^(l) + MLP( (1 + ε)·h_v^(l) + α · Σ_{u→v} ReLU(h_u^(l) + W_in·e_uv) + (1 − α) · Σ_{v→w} ReLU(h_w^(l) + W_out·e_vw) ) )"),
    (r"$$\mathcal{L} = (1 - \lambda)\,\frac{\mathrm{MSE}(s, t)}{\mathrm{Var}(t)} + \lambda\,\frac{\mathrm{RankNet}(s, t)}{\log 2}$$",
     "L = (1 − λ) · MSE(s, t) / Var(t)  +  λ · RankNet(s, t) / log(2)"),
]

INLINE_MATH = [
    (r"$$\mathcal{C} \subseteq \mathcal{G}$$", "C ⊆ G"),
    (r"$$\mathcal{G} \setminus \mathcal{C}$$", "G \\ C"),
    (r"$$\mathcal{G}$$", "G"),
    (r"$$\mathcal{C}$$", "C"),
    (r"$$m(x)$$", "m(x)"),
    (r"$$W_{\text{dec}}[i]$$", "W_dec[i]"),
    (r"$$A[t, s]$$", "A[t, s]"),
    (r"$$J_{(l,p)\to(l',p')}$$", "J_{(l,p)→(l',p')}"),
    (r"$$a_s \cdot W_{\text{dec}}[s]$$", "a_s · W_dec[s]"),
    (r"$$W_{\text{enc}}[t]$$", "W_enc[t]"),
    (r"$$m(x) = z_a - z_f$$", "m(x) = z_a − z_f"),
    (r"$$A[t, s] = a_s \cdot \big(W_{\text{dec}}[s]^\top J_{(l,p)\to(l',p')}\, W_{\text{enc}}[t]\big)$$", "A[t, s] = a_s · (W_dec[s]ᵀ · J_{(l,p)→(l',p')} · W_enc[t])"),
    (r"$$W_U[a] - W_U[f]$$", "W_U[a] − W_U[f]"),
    (r"$$i$$", "i"), (r"$$s$$", "s"), (r"$$t$$", "t"), (r"$$l$$", "l"), (r"$$l'$$", "l'"),
    (r"$v = (\text{layer } l, \text{position } p, \text{feature } i)$", "v = (layer l, position p, feature i)"),
    (r"$a_v \cdot W_{\text{dec}}[l, i]$", "a_v · W_dec[l, i]"),
    (r"$\ge 0.99999$", "≥ 0.99999"),
    (r"$1.1 \times 10^{-5}$", "1.1 × 10⁻⁵"),
    (r"$2.6 \times 10^{-5}$", "2.6 × 10⁻⁵"),
    (r"$0.017$", "0.017"),
    (r"$t_v = \log(1 + 100\,|\Delta_v|)$", "t_v = log(1 + 100 |Δ_v|)"),
    (r"$\phi(h_u, e_{uv}) = \mathrm{ReLU}(h_u + W e_{uv})$", "φ(h_u, e_uv) = ReLU(h_u + W·e_uv)"),
    (r"$h_v \in \mathbb{R}^d$", "h_v ∈ ℝᵈ"),
    (r"$\alpha = \sigma(\text{mix}) \in (0, 1)$", "α = sigmoid(mix) ∈ (0, 1)"),
    (r"$s_v = w^\top h_v^{(4)}$", "s_v = wᵀ h_v^(4)"),
    (r"$\lambda \in [0, 1]$", "λ ∈ [0, 1]"),
    (r"$\lambda \in \{0, 0.1, 0.25, 0.5, 0.75, 0.9, 1\}$", "λ ∈ {0, 0.1, 0.25, 0.5, 0.75, 0.9, 1}"),
    (r"$\lambda = 0.75\text{–}0.9$", "λ = 0.75–0.9"),
    (r"$\lambda = 0.5$", "λ = 0.5"), (r"$\lambda = 0.9$", "λ = 0.9"), (r"$\lambda = 0.75$", "λ = 0.75"),
    (r"$p = 0.002$", "p = 0.002"),
    (r"$p = 9 \times 10^{-12}$", "p = 9 × 10⁻¹²"),
    (r"$p = 0.024$", "p = 0.024"),
    (r"$p = 5.7 \times 10^{-21}$", "p = 5.7 × 10⁻²¹"),
    (r"$\lambda = 0$", "λ = 0"), (r"$\lambda = 1$", "λ = 1"),
    (r"$R^2 \approx 0.50$", "R² ≈ 0.50"), (r"$R^2$", "R²"),
    (r"$k \in \{0, 5, 10, 20, 50, 100, 200, 300, 500, 750\}$", "k ∈ {0, 5, 10, 20, 50, 100, 200, 300, 500, 750}"),
    (r"$1{,}000 - k$", "1,000 − k"),
    (r"$1 - |m_{\text{clean}} - m_{\text{kept-}k}| / |m_{\text{clean}}|$", "1 − |m_clean − m_kept-k| / |m_clean|"),
    (r"$m_{\text{kept-}k} / m_{\text{clean}}$", "m_kept-k / m_clean"),
    (r"$m_{\text{kept-}k} > 0$", "m_kept-k > 0"),
    (r"$k = 50\text{–}500$", "k = 50–500"),
    (r"$k = 10$", "k = 10"), (r"$k = 50$", "k = 50"), (r"$k = 100$", "k = 100"), (r"$k = 500$", "k = 500"),
    (r"$k \le 10$", "k ≤ 10"), (r"$k \ge 50$", "k ≥ 50"),
    (r"$+\Delta_v$", "+Δ_v"), (r"$-\Delta_v$", "−Δ_v"), (r"$|\Delta_v|$", "|Δ_v|"),
    (r"$z_a(x) - \frac{1}{|V|}\sum_w z_w(x)$", "z_a(x) − (1/|V|) ∑_w z_w(x)"),
    (r"$\hat{m}(G, z)$", "m̂(G, z)"),
    (r"$z \in \{0, 1\}^{1000}$", "z ∈ {0, 1}¹⁰⁰⁰"),
    (r"$k = 5 / 10 / 20$", "k = 5 / 10 / 20"),
    (r"$k \le 20$", "k ≤ 20"),
    (r"$a_v - \theta_v$", "a_v − θ_v"),
    (r"$p = 2 \times 10^{-83}$", "p = 2 × 10⁻⁸³"),
    (r"$\to$", "→"),
    (r"$z$", "z"),
    (r"$\mathrm{symlog}(z) = \mathrm{sign}(z)\log(1 + |z|)$", "symlog(z) = sign(z) · log(1 + |z|)"),
    (r"$\mathbf{x}_v \in \mathbb{R}^{17}$", "x_v ∈ ℝ¹⁷"),
    (r"$\mathbb{1}[p = T - 1]$", "1[p = T − 1]"),
    (r"$\log(1 + a_v)$", "log(1 + a_v)"),
    (r"$\mathrm{symlog}(100 \cdot A_{\text{out}, v} / |m(x)|)$", "symlog(100 · A_{out,v} / |m(x)|)"),
    (r"$\log_{10}(\text{influence}_v)$", "log₁₀(influence_v)"),
    (r"$\log(1 + \text{deg}_{\text{in}})$", "log(1 + deg_in)"),
    (r"$\log(1 + \text{deg}_{\text{out}})$", "log(1 + deg_out)"),
    (r"$|\text{weight}|$", "|weight|"),
    (r"$\mathrm{symlog}(\sum_u A_{v,u})$", "symlog(∑_u A_{v,u})"),
    (r"$\mathrm{symlog}(\sum_u |A_{v,u}|)$", "symlog(∑_u |A_{v,u}|)"),
    (r"$\mathbf{e}_{uv} = [\mathrm{symlog}(w_{uv}),\; w_{uv} / \sum_{u'} |w_{u'v}|]$", "e_uv = [symlog(w_uv), w_uv / ∑ |w_{u'v}|]"),
    (r"$\mathrm{symlog}(w_{uv} / (a_v - \theta_v))$", "symlog(w_uv / (a_v − θ_v))"),
    (r"$\mathbb{1}[a_v - w_{uv} \le \theta_v]$", "1[a_v − w_uv ≤ θ_v]"),
    (r"$[0, 1]$", "[0, 1]"),
    (r"$l / L$", "l / L"),
    (r"$p / (T - 1)$", "p / (T − 1)"),
    (r"$T_v$", "T_v"),
    (r"$\mathcal{G} = (\mathcal{V}, \mathcal{E})$", "G = (V, E)"),
    (r"$v \in \mathcal{V}_{\text{feat}}$", "v ∈ V_feat"),
    (r"$(u \to v) \in \mathcal{E}$", "(u → v) ∈ E"),
    (r"$w_{uv} = A[v, u]$", "w_uv = A[v, u]"),
    (r"$f_\theta(\mathcal{G})_v$", "f_θ(G)_v"),
    (r"$\mathcal{G}$", "G"),
    (r"$\times$", "×"),
    (r"$a \ne f$", "a ≠ f"),
    (r"$k = 16$", "k = 16"),
    (r"$\approx 15{,}600$", "≈ 15,600"),
    (r"$s_v = w^\top h_v^{(4)}$", "s_v = wᵀ h_v^(4)"),
    (r"$(u \to v)$", "(u → v)"),
    (r"$(v \to u)$", "(v → u)"),
    (r"$10\%\text{–}25\%$", "10%–25%"),
    (r"$R^2 = -47$", "R² = −47"),
    (r"$z = +91.3$", "z = +91.3"),
    (r"$w_{uv} > a_v - \theta_v$", "w_uv > a_v − θ_v"),
    (r"$O(N^2)$", "O(N²)"),
    (r"$p < 10^{-23}$", "p < 10⁻²³"),
    (r"$s_v$", "s_v"), (r"$u$", "u"),
    (r"$\le 2.6 \times 10^{-5}$", "≤ 2.6 × 10⁻⁵"),
    (r"$|\Delta_v| < 1\%$", "|Δ_v| < 1%"),
    (r"$k = 200$", "k = 200"),
    (r"$A[t, s] = a_s \cdot W_{\text{dec}}[s]^\top J_{(l,p)\to(l',p')} W_{\text{enc}}[t]$", "A[t, s] = a_s · W_dec[s]ᵀ J_{(l,p)→(l',p')} W_enc[t]"),
    (r"$s$", "s"), (r"$t$", "t"),
    (r"$m = +6.33$", "m = +6.33"),
    (r"$m = +4.59$", "m = +4.59"),
    (r"$S_2$", "S₂"), (r"$S_1$", "S₁"),
    (r"$m = +2.62$", "m = +2.62"),
    (r"$k = 16$", "k = 16"),
    (r"$|\text{effect}|$", "|effect|"),
    (r"$m(x) \ge 1.0$", "m(x) ≥ 1.0"), (r"$\ge 1.0$", "≥ 1.0"),
    (r"$(l, p)$", "(l, p)"), (r"$u \to v$", "u → v"), (r"$v \to w$", "v → w"),
    (r"$\rho$", "ρ"), (r"$t_v$", "t_v"), (r"$a_v$", "a_v"), (r"$e_{uv}$", "e_uv"),
    (r"$x$", "x"), (r"$a$", "a"), (r"$f$", "f"), (r"$v$", "v"), (r"$k$", "k"),
]


def inline_md(text: str) -> str:
    for a, b in INLINE_MATH:
        text = text.replace(a, b)
    # Escape HTML first, then apply inline markdown
    text = html.escape(text)
    # Links [label](url)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<a href="\2">\1</a>', text)
    # Inline code `...`
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    # Bold **...** (non-greedy so nested *italic* inside **bold** works!)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    # Italic *...*
    text = re.sub(r"\*([^*]+?)\*", r"<em>\1</em>", text)
    return text


def convert(md_text: str) -> str:
    # Remove the Lor-specific reading tip about collapsible boxes (in Medium they are blockquotes)
    md_text = re.sub(r"\*Reading tip:.*?\*\n+", "", md_text)

    # Convert <details><summary>...</summary> ... </details> into clean, native Medium subsections/lists (Readability drops multi-paragraph <blockquote>s!)
    def _details_to_quote(m):
        summary = re.sub(r"</?strong>", "", m.group(1)).strip()
        body = m.group(2).strip()
        return f"\n**💡 Primer — {summary}**\n\n{body}\n"

    md_text = re.sub(
        r"<details>\s*<summary>(.*?)</summary>(.*?)</details>",
        _details_to_quote, md_text, flags=re.S
    )

    lines = md_text.splitlines()
    out = []
    i = 0
    table_idx = 0
    while i < len(lines):
        ln = lines[i]

        # Display equations
        if ln.strip().startswith("$$") and ln.strip().endswith("$$") and len(ln.strip()) > 4:
            eq = ln.strip()
            for a, b in LATEX_REPL:
                if eq == a:
                    eq = b
                    break
            out.append(f'<p style="text-align:center;font-family:Georgia,serif;font-size:1.05em;"><strong>{html.escape(eq)}</strong></p>')
            i += 1
            continue

        # Code blocks
        if ln.startswith("```"):
            i += 1
            code_lines = []
            while i < len(lines) and not lines[i].startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # closing ```
            out.append("<pre><code>" + html.escape("\n".join(code_lines)) + "</code></pre>")
            continue

        # Markdown tables -> crisp PNG figure
        if ln.startswith("|") and i + 1 < len(lines) and lines[i + 1].startswith("|---"):
            while i < len(lines) and lines[i].startswith("|"):
                i += 1
            fname, cap = TABLE_MAP[table_idx]
            table_idx += 1
            out.append(f'<figure><img src="{BASE_IMG}{fname}" alt="{html.escape(cap)}"><figcaption>{html.escape(cap)}</figcaption></figure>')
            continue

        # Images + optional italic caption on next line
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", ln)
        if m_img:
            alt, path = m_img.group(1), m_img.group(2)
            fname = Path(path).name
            cap = alt
            if i + 1 < len(lines) and lines[i + 1].startswith("*Figure"):
                cap = lines[i + 1].strip().strip("*")
                i += 1
            out.append(f'<figure><img src="{BASE_IMG}{fname}" alt="{html.escape(alt)}"><figcaption>{inline_md(cap)}</figcaption></figure>')
            i += 1
            continue

        # Headings
        if ln.startswith("# "):
            out.append(f"<h1>{inline_md(ln[2:].strip())}</h1>")
            i += 1
            continue
        if ln.startswith("## "):
            out.append(f"<h2>{inline_md(ln[3:].strip())}</h2>")
            i += 1
            continue
        if ln.startswith("### "):
            out.append(f"<h3>{inline_md(ln[4:].strip())}</h3>")
            i += 1
            continue
        if ln.startswith("#### "):
            out.append(f"<h3>{inline_md(ln[5:].strip())}</h3>")
            i += 1
            continue

        # Horizontal rule (skip any <hr> in the first 8 elements so Readability doesn't discard header above <hr>!)
        if ln.strip() == "---":
            if len(out) >= 8:
                out.append("<hr>")
            i += 1
            continue

        # Blockquote -> render multi-line callouts (like Dataset/Code/Colab links) as clean <p> lines, and single-line prompt examples as a crisp <p><em>...</em></p> so Medium Readability NEVER strips them!
        if ln.startswith(">"):
            q = []
            while i < len(lines) and lines[i].startswith(">"):
                val = lines[i][1:].strip()
                if val:
                    q.append(val)
                i += 1
            if len(q) >= 2 and "Dataset" in q[0]:
                out.append("<p>" + "<br>".join(inline_md(x) for x in q) + "</p>")
            else:
                for x in q:
                    out.append(f"<p style=\"padding-left:18px;border-left:3px solid #248788;\">{inline_md(x)}</p>")
            continue

        # Unordered list
        if ln.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(f"<li>{inline_md(lines[i][2:].strip())}</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
            continue

        # Ordered list
        if re.match(r"^\d+\.\s+", ln):
            items = []
            while i < len(lines) and re.match(r"^\d+\.\s+", lines[i]):
                item_txt = re.sub(r"^\d+\.\s+", "", lines[i]).strip()
                items.append(f"<li>{inline_md(item_txt)}</li>")
                i += 1
            out.append("<ol>" + "".join(items) + "</ol>")
            continue

        # Blank line
        if not ln.strip():
            i += 1
            continue

        # Regular paragraph
        p_lines = []
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", ">", "-", "```", "|", "![", "$$")) and not re.match(r"^\d+\.\s+", lines[i]):
            p_lines.append(lines[i].strip())
            i += 1
        out.append(f"<p>{inline_md(' '.join(p_lines))}</p>")

    body = "\n".join(out)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Learning to Prune Language Model Circuits with Graph Neural Networks</title>
<meta property="og:title" content="Learning to Prune Language Model Circuits with Graph Neural Networks">
<meta name="author" content="Arjun Gupte, Mridul Agarwal, Sarthak Mangla">
<meta property="article:published_time" content="2026-12-10T00:00:00Z">
<style>
  body {{ font-family: Georgia, serif; max-width: 740px; margin: 40px auto; padding: 0 20px; line-height: 1.65; color: #242424; }}
  h1, h2, h3 {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #191919; }}
  figure {{ margin: 28px 0; text-align: center; }}
  figure img {{ max-width: 100%; height: auto; }}
  figcaption {{ font-size: 0.9em; color: #6b6b6b; margin-top: 8px; }}
  blockquote {{ border-left: 3px solid #248788; margin: 20px 0; padding: 4px 16px; color: #3a4a5a; background: #f7fafb; }}
  pre {{ background: #f4f6f8; padding: 14px; overflow-x: auto; border-radius: 4px; font-size: 0.85em; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
</style>
</head>
<body>
<article>
{body}
</article>
</body>
</html>
"""


if __name__ == "__main__":
    html_out = convert(MD_PATH.read_text())
    OUT_PATH.write_text(html_out)
    # Sanity check: zero leftover raw LaTeX dollar signs or \text commands!
    leftover = [m.group(0) for m in re.finditer(r"\$[^$\n]{1,40}\$|\\text|\\Delta|\\lambda|\\alpha|\\rho", html_out)]
    print(f"Wrote {OUT_PATH} ({len(html_out):,} bytes) | leftover LaTeX matches: {len(leftover)}", leftover[:5])
