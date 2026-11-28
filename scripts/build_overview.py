"""Build the one-page overview (docs/overview.pdf, docs/overview.png) from the generated model
validation report, docs/results/MODEL_VALIDATION.md. Every number is parsed from that file.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from _page import BAD, BLUE, INK2, M, ORANGE, W, Page

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "results" / "MODEL_VALIDATION.md"
REPO_URL = "github.com/narasimhamungi/corporate-default-model"
NAMES = {"logistic_oof": "Logistic (fitted)", "gbm_oof": "Gradient boosting", "altman_zpp": "Altman Z''"}


def table(text: str, first: str) -> pd.DataFrame:
    lines = text.splitlines()
    i = next(k for k, line in enumerate(lines) if line.replace(" ", "").startswith("|" + first.replace(" ", "") + "|"))
    head = [c.strip() for c in lines[i].strip("|").split("|")]
    rows = []
    for line in lines[i + 2:]:
        if not line.startswith("|"):
            break
        rows.append([c.strip() for c in line.strip("|").split("|")])
    return pd.DataFrame(rows, columns=head)


def num(text: str, pattern: str) -> float:
    return float(re.search(pattern, text).group(1))


def main() -> None:
    t = REPORT.read_text()
    obs, issuers = int(num(t, r"Observations: \*\*(\d+)\*\*")), int(num(t, r"across \*\*(\d+)\*\* issuers"))
    pos = int(num(t, r"observations: \*\*(\d+)\*\*, drawn"))
    hard = num(t, r"hardness[^:]*:\*\*\s*([\d.]+)% of surviving")
    auc = table(t, "model | AUC")
    diff = num(t, r"Paired AUC difference.*?\*\*([-\d.]+)\*\*")
    lo, hi = (float(x) for x in re.search(r"Paired AUC difference.*?\n- 95% interval: \[([-\d.]+), ([-\d.]+)\]", t).groups())
    coef = table(t, "feature | coefficient").astype({"coefficient": float})
    viol = coef[coef["sign_consistent"] == "False"]
    pd_before = num(t, r"Mean PD before prior correction: \*\*([\d.]+)%")
    pd_after = num(t, r"Mean PD after prior correction: \*\*([\d.]+)%")
    pop = num(t, r"Population default rate used for correction: \*\*([\d.]+)%")
    psi = table(t, "feature | psi").astype({"psi": float})
    main3 = auc[auc["model"].isin(NAMES)].copy()
    main3["auc"] = main3["AUC"].astype(float)
    ci = main3["95% CI (cluster bootstrap)"].str.extract(r"\[([\d.]+), ([\d.]+)\]").astype(float)
    main3["lo"], main3["hi"] = ci[0], ci[1]
    lg, alt = main3.set_index("model").loc["logistic_oof"], main3.set_index("model").loc["altman_zpp"]

    p = Page("Corporate default model on real bankruptcies",
             f"Probability of default, LGD, EAD, expected loss and Basel IRB capital, built on SEC filings from US companies "
             f"that went bankrupt and validated against the distress model a credit analyst would reach for first, Altman Z''. "
             f"A methodology demonstration on a small sample ({obs} issuer-years, {issuers} issuers), reported with its limits.")
    y = p.flow(["Pre-bankruptcy 10-Ks\nfrom SEC EDGAR,\npoint in time", f"{len(coef)} credit features\nper issuer-year",
                "Logistic and\ngradient boosting,\ncross-fitted", "Benchmark vs\nAltman Z''", "Calibrate, correct\nto a population\ndefault rate",
                "Grades, LGD,\nEAD, IRB capital"], p.y0)
    y = p.tiles([(f"{obs} / {pos}", f"issuer-years / defaults,\nfrom {issuers} issuers"),
                 (f"{lg['auc']:.3f} vs {alt['auc']:.3f}", "out-of-fold AUC, fitted\nmodel vs Altman Z''"),
                 (f"{diff:+.3f}", f"paired AUC gain, 95% interval\n{lo:+.3f} to {hi:+.3f}"),
                 (f"{len(viol)} of {len(coef)}", "coefficients with the wrong\nsign, reported, not forced")], y + 5)

    # chart 1: AUC with intervals
    a1 = p.chart(M + 30, y + 13, 56, 38, "AUC with 95% interval (issuer bootstrap)", grid="x")
    rows = main3.iloc[::-1].reset_index(drop=True)
    for i, r in rows.iterrows():
        colr = ORANGE if r["model"] == "altman_zpp" else BLUE
        a1.plot([r["lo"], r["hi"]], [i, i], color=colr, lw=2)
        a1.scatter(r["auc"], i, color=colr, s=28, zorder=3, edgecolor="white", linewidth=1)
        a1.text(r["hi"] + 0.01, i, f"{r['auc']:.3f}", va="center", fontsize=6.2)
    a1.axvline(0.5, color=INK2, ls=":", lw=0.8)
    a1.set_yticks(range(len(rows)), [NAMES[m] for m in rows["model"]], fontsize=6.4)
    a1.set_xlim(0.45, 1.05)
    a1.set_ylim(-0.6, len(rows) - 0.4)
    a1.tick_params(axis="y", length=0)
    a1.spines["left"].set_visible(False)

    # chart 2: coefficients
    a2 = p.chart(128, y + 13, W - M - 128, 38, "Logistic coefficients (red: wrong sign)", grid="x")
    c = coef.sort_values("coefficient")
    a2.barh(range(len(c)), c["coefficient"], color=[BAD if s == "False" else BLUE for s in c["sign_consistent"]],
            height=0.6)
    a2.set_yticks(range(len(c)), c["feature"], fontsize=5.9)
    a2.axvline(0, color=INK2, lw=0.6)
    a2.tick_params(axis="y", length=0)
    a2.spines["left"].set_visible(False)

    # chart 3: PSI
    y2 = y + 13 + 38 + 14
    a3 = p.chart(M + 30, y2, 56, 36, "Feature drift, early vs late window (PSI)", grid="x")
    s = psi.sort_values("psi")
    a3.barh(range(len(s)), s["psi"], color=[BAD if v > 0.25 else BLUE for v in s["psi"]], height=0.6)
    a3.axvline(0.25, color=INK2, ls="--", lw=0.8)
    a3.set_yticks(range(len(s)), s["feature"], fontsize=5.9)
    a3.tick_params(axis="y", length=0)
    a3.spines["left"].set_visible(False)

    # chart 4: prior correction
    a4 = p.chart(128, y2, W - M - 128, 36, "Mean PD before and after prior correction (%)")
    bars = a4.bar(["sample\n(defaults oversampled)", f"corrected to a\n{pop:.0f}% population rate"], [pd_before, pd_after],
                  color=[ORANGE, BLUE], width=0.5)
    for b in bars:
        a4.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.2, f"{b.get_height():.2f}%", ha="center", fontsize=6.3)
    a4.set_ylim(0, pd_before * 1.25)
    y3 = y2 + 36 + 11

    drift = (psi["psi"] > 0.25).sum()
    p.heading("What the validation says", M, y3, size=9.5)
    end = p.bullets([
        f"The fitted model reaches an out-of-fold AUC of {lg['auc']:.3f} against {alt['auc']:.3f} for Altman Z'', but a paired "
        f"issuer-level bootstrap cannot tell them apart (gain {diff:+.3f}, interval {lo:+.3f} to {hi:+.3f}). That null result "
        f"is the finding.",
        f"The task is easy by design: only {hard:.1f}% of surviving-issuer observations look speculative-grade, so a high AUC "
        f"measures the gap between large investment-grade issuers and bankruptcy, not skill within high yield.",
        f"{len(viol)} coefficients ({', '.join(viol['feature'])}) contradict credit priors and are reported, not corrected. "
        f"{drift} of {len(psi)} features shift materially between the early and late windows.",
        f"Defaults are oversampled, so PDs are corrected to an assumed {pop:.0f}% population rate: mean PD {pd_before:.2f}% "
        f"becomes {pd_after:.2f}%. The correction fixes the level, not a control group that is not a random sample.",
    ], y3 + 6.5, width=130, size=7.2)
    p.footer("Source: docs/results/MODEL_VALIDATION.md, generated by the pipeline from SEC XBRL filings. A methodology "
             "demonstration, not a production PD model. Built by scripts/build_overview.py. " + REPO_URL, end)
    p.save(ROOT / "docs")


if __name__ == "__main__":
    main()
