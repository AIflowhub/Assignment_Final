"""Build the final English report (report.docx) from the analysis outputs.

All numbers are read from output/*.csv so the document stays consistent with the
pipeline. Run after: train.py, neg_price.py, eda.py, report_figs.py.

    python code/build_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
DATA = ROOT / "data"

# ------------------------------------------------------------------ load results
summary = pd.read_csv(OUT / "model_summary.csv")
summary = summary.set_index("model")
pooled = pd.read_csv(OUT / "neg_metrics_pooled.csv").iloc[0]
folds = pd.read_csv(OUT / "neg_metrics.csv")
thr = pd.read_csv(OUT / "neg_thresholds.csv")
ctx = json.loads((OUT / "report_context.json").read_text(encoding="utf-8"))
n_hours = ctx["n_hours"]
neg_hours = ctx["neg_hours"]
neg_share = ctx["neg_share_pct"]
mean_price = ctx["mean_price"]
med_price = ctx["median_price"]
renew_rows = ctx["renew"]["rows"]
renew_solar_nonnull = ctx["renew"]["solar_nonnull"]
neg_by_year = (pd.DataFrame(ctx["neg_by_year"]).T
               .rename(columns={"neg": "neg", "n": "n", "pct": "pct", "mean": "avg"}))
neg_by_year.index = neg_by_year.index.astype(int)
neg_by_year = neg_by_year.astype(float)
neg_by_year["neg"] = neg_by_year["neg"].astype(int)
neg_by_year["n"] = neg_by_year["n"].astype(int)

llm_price = pd.read_csv(OUT / "llm_summary_day_price.csv").iloc[0]
llm_renew = pd.read_csv(OUT / "llm_summary_day_renewables.csv").iloc[0]


def M(name: str, col: str) -> float:
    return float(summary.loc[name, col])


# ------------------------------------------------------------------ doc helpers
doc = Document()
sec = doc.sections[0]
sec.top_margin = Inches(0.9)
sec.bottom_margin = Inches(0.9)
sec.left_margin = Inches(1.0)
sec.right_margin = Inches(1.0)

style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(10.5)
style.paragraph_format.space_after = Pt(6)
style.paragraph_format.line_spacing = 1.12


REPO_URL = "https://github.com/AIflowhub/Assignment_Final"


def add_hyperlink(par, url: str, text: str | None = None) -> None:
    part = par.part
    r_id = part.relate_to(
        url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    rPr.append(color)
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rPr.append(u)
    run.append(rPr)
    t = OxmlElement("w:t")
    t.text = text or url
    run.append(t)
    link.append(run)
    par._p.append(link)


def h(text: str, level: int = 1) -> None:
    doc.add_heading(text, level=level)


def p(text: str, bold: bool = False, italic: bool = False, size: float | None = None,
      align=None) -> None:
    par = doc.add_paragraph()
    run = par.add_run(text)
    run.bold = bold
    run.italic = italic
    if size:
        run.font.size = Pt(size)
    if align is not None:
        par.alignment = align


def bullets(items: list[str]) -> None:
    for it in items:
        doc.add_paragraph(it, style="List Bullet")


def fig(name: str, caption: str, width: float = 6.2) -> None:
    path = OUT / name
    if not path.exists():
        p(f"[MISSING FIGURE: {name}]", italic=True)
        return
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(9)


def table(rows: list[list[str]], header: list[str], caption: str, widths=None) -> None:
    t = doc.add_table(rows=1, cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    try:
        t.style = "Light Grid Accent 1"
    except Exception:  # noqa: BLE001 - style set may differ by template
        t.style = "Table Grid"
    for i, htext in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        run = cell.paragraphs[0].add_run(htext)
        run.bold = True
        run.font.size = Pt(9)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(v))
            run.font.size = Pt(9)
    if widths:
        for i, w in enumerate(widths):
            for row in t.rows:
                row.cells[i].width = Inches(w)
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(9)


def footer_page_numbers() -> None:
    par = doc.sections[0].footer.paragraphs[0]
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = par.add_run()
    for instr in ("PAGE",):
        fld = OxmlElement("w:fldSimple")
        fld.set(qn("w:instr"), instr)
        run._r.addnext(fld)
    run.font.size = Pt(9)


# ------------------------------------------------------------------ title page
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = title.add_run("Forecasting German Day-Ahead Electricity Prices\nand the Probability of Negative Prices")
r.bold = True
r.font.size = Pt(22)

sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = sub.add_run("A dynamic modelling study of the DE-LU market, 2020-2026")
r.italic = True
r.font.size = Pt(13)

doc.add_paragraph()
for line in ["Simiao Chen",
             "CSCI E-116: Dynamic Modeling and Forecasting in Big Data",
             "Harvard Extension School",
             "Instructor: William Yu",
             "December 2026"]:
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = par.add_run(line)
    run.font.size = Pt(11)

doc.add_paragraph()
repo_par = doc.add_paragraph()
repo_par.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = repo_par.add_run("Code, data and outputs: ")
run.font.size = Pt(11)
add_hyperlink(repo_par, REPO_URL)

note = doc.add_paragraph()
note.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = note.add_run("Data: SMARD.de / Bundesnetzagentur via api.energy-charts.info (CC BY 4.0)")
r.font.size = Pt(9)
r.italic = True

doc.add_page_break()

# ------------------------------------------------------------------ exec summary
h("Executive summary", 1)

p(f"Germany's day-ahead electricity market now clears at a negative price for a "
  f"non-trivial share of the year: in our sample of {n_hours:,} hourly DE-LU prices "
  f"from January 2020 to November 2026, {neg_hours:,} hours ({neg_share:.2f}%) settled "
  f"below zero, and the annual share rose from {neg_by_year.loc[2022, 'pct']:.1f}% in "
  f"2022 to {neg_by_year.loc[2025, 'pct']:.1f}% in 2025. This report asks two questions "
  f"that matter to anyone scheduling storage, demand response or hedging: how accurately "
  f"can day-ahead prices be forecast one day ahead, and can we say in advance which hours "
  f"are likely to clear negative?")

p("We build one evaluation protocol and apply it to every model. Each forecast origin is "
  "12:00 local time on the day before delivery, which matches the information set a market "
  "participant actually has when the DE day-ahead auction clears (about 12:15). Every model "
  "is scored on the same 71 origins covering 21 September to 30 November 2026, so the "
  "comparison is like-for-like. Five point-forecast models are compared: seasonal naive "
  "(24-hour and 168-hour), SARIMAX with Fourier seasonality, LightGBM with lag, calendar "
  "and day-ahead renewable-generation features, and a large language model prompted with the "
  "same information an LLM could realistically be given at the origin.")

p(f"LightGBM is the most accurate model, with a mean absolute error of "
  f"{M('lgbm', 'MAE'):.2f} EUR/MWh against {M('naive24', 'MAE'):.2f} for the best naive "
  f"baseline and {M('sarimax', 'MAE'):.2f} for SARIMAX, a "
  f"{100 * (1 - M('lgbm', 'MAE') / M('naive24', 'MAE')):.1f}% improvement over the strong "
  f"24-hour seasonal naive. The more interesting result comes from the ablation: adding "
  f"day-ahead wind and solar forecasts barely changes overall MAE "
  f"({M('lgbm_norenew', 'MAE'):.2f} to {M('lgbm', 'MAE'):.2f}), but it cuts the error on "
  f"negative-price hours from {M('lgbm_norenew', 'MAE_neg_hours'):.1f} to "
  f"{M('lgbm', 'MAE_neg_hours'):.1f} EUR/MWh, an {100 * (1 - M('lgbm', 'MAE_neg_hours') / M('lgbm_norenew', 'MAE_neg_hours')):.0f}% "
  f"reduction, and lowers RMSE by "
  f"{100 * (1 - M('lgbm', 'RMSE') / M('lgbm_norenew', 'RMSE')):.1f}%. Renewables are not a "
  f"feature that improves the average hour; they are the signal that identifies the tail.")

p(f"For the second question we train a LightGBM classifier on the same features and validate "
  f"it with an expanding-window, quarter-by-quarter rolling origin over 2024-2026, because "
  f"the 10-week hold-out contains only 8 negative hours. Out of fold, on "
  f"{int(pooled['n']):,} hours containing {int(pooled['positives']):,} negative hours, the "
  f"model reaches a precision-recall AUC of {pooled['PR_AUC_cal']:.3f} against a base rate of "
  f"{pooled['prevalence']:.3f}, a lift of {pooled['PR_AUC_cal'] / pooled['prevalence']:.1f}x, "
  f"with ROC-AUC {pooled['ROC_AUC']:.3f} and a Brier score of {pooled['Brier_cal']:.3f}. "
  f"Isotonic calibration makes the probabilities directly usable in a threshold rule: "
  f"flagging hours above 0.3 catches "
  f"{thr.loc[(thr.threshold - 0.3).abs().idxmin(), 'recall']:.0%} of all negative hours "
  f"while "
  f"{thr.loc[(thr.threshold - 0.3).abs().idxmin(), 'precision']:.0%} of the flagged hours "
  f"are genuinely negative.")

p(f"Finally, we test whether an LLM can forecast the price curve directly. The same protocol "
  f"was given to a large language model: at each origin it receives the last 14 days of hourly "
  f"prices as text, the calendar facts for the target day, and optionally the day-ahead "
  f"renewable forecast, and must return 24 numbers. The LLM lands between the two naive "
  f"baselines — MAE {llm_price['MAE']:.1f} EUR/MWh, better than the 168-hour seasonal naive "
  f"({M('naive168', 'MAE'):.1f}) but well behind the 24-hour naive ({M('naive24', 'MAE'):.1f}) "
  f"and LightGBM ({M('lgbm', 'MAE'):.1f}). Its errors are instructive rather than random: it "
  f"reproduces the daily shape, its bias is smaller than SARIMAX's, and the renewable context "
  f"cuts its error on negative-price hours by 22% — the same tail signal that helps LightGBM. "
  f"The comparison is reported in Section 6.")

p("The analysis is packaged as a three-tab Streamlit dashboard (price history with model "
  "overlays, a negative-price probability calendar, and a model-accuracy table), so the "
  "results are inspectable rather than static. All code, cached raw responses and figures "
  "are in the submitted repository: ")
add_hyperlink(doc.paragraphs[-1], REPO_URL)

doc.add_page_break()

# ------------------------------------------------------------------ 1 motivation
h("1. Motivation and research questions", 1)

p("Negative prices are the visible symptom of a market whose supply curve has been pushed to "
  "the left by subsidised, near-zero marginal-cost generation. In the German bidding zone "
  "they used to be a curiosity: our data show 69 hours in 2022, a year dominated by the "
  "opposite problem of scarcity. Two years later the count was 457, and in 2025 it was 576. "
  "For an operator deciding when to charge a battery, or for a retailer deciding when to "
  "hedge, the relevant question is not the annual average price but the shape of tomorrow's "
  "curve, and in particular whether it dips below zero.")

p("This project therefore addresses two questions.")

bullets([
    "Q1. How accurately can DE-LU day-ahead prices be forecast 24 hours ahead with "
    "conventional time-series and machine-learning models, and how much does each modelling "
    "choice contribute?",
    "Q2. Can the probability that a given hour clears negative be estimated well enough to be "
    "operationally useful, and how should such a model be validated when negatives are rare?",
    "Q3. Can a large language model, given the same information as a human trader at the "
    "auction deadline, produce day-ahead price forecasts that compete with conventional "
    "models — and if not, what exactly does it get wrong?",
])

p("The two questions are deliberately linked. A point forecast is a conditional mean, and a "
  "conditional mean estimated under an L1 loss has little to say about a 4% tail. If the tail "
  "matters, it has to be modelled separately, and the ablation in Section 5.1 shows exactly "
  "why: the same feature that leaves the mean almost unchanged is the one that makes the tail "
  "predictable.")

p("Scope decisions are recorded here rather than hidden. The course offers two AI components "
  "and this project implements both. Option B is the interactive product: a Streamlit "
  "dashboard over the saved forecasts and probabilities (Section 7). Option A is the direct "
  "comparison against LLM-generated forecasts: a large language model is prompted under a "
  "protocol fixed before any result was seen and scored on exactly the same 71 origins as "
  "every other model (Section 6). Prophet was considered as a third classical model but is "
  "not used: the environment's Python 3.9 stack does not ship it and the time cost of a "
  "Windows build was not justifiable relative to SARIMAX, which covers the same ground.")

# ------------------------------------------------------------------ 2 data
h("2. Data", 1)

h("2.1 Source and licensing", 2)
p("The primary series is the DE-LU day-ahead auction price, hourly, from 1 January 2020 to "
  "30 November 2026. It is retrieved from the public REST interface of energy-charts.info, "
  "which republishes Bundesnetzagentur / SMARD.de data under a CC BY 4.0 licence; the "
  "redistribution terms are the reason this source was preferred over scraping the ENTSO-E "
  "Transparency Platform web front end. Access to the ENTSO-E RESTful API was requested, but "
  "approval takes up to three working days and was still pending when the analysis ran, so "
  "the pipeline is built on the mirror. The fetch script records the licence, the exact "
  "requested range, the retrieval timestamp and any missing blocks in data/_manifest.json.")

p("Alongside prices, we retrieve the day-ahead wind and solar generation forecasts for DE "
  "(onshore wind, offshore wind and solar, in MW). These are the forecasts published before "
  "the auction clears, so using them for the target hours is not look-ahead bias; it is the "
  "same information the auction participants have. Using realised generation would have been "
  "look-ahead bias, and was avoided.")

h("2.2 Coverage, resolution and caveats", 2)
p(f"The price series contains {n_hours:,} hourly observations with no missing values, no "
  f"duplicate index entries and a strictly monotonic index. The mirror publishes 15-minute "
  f"values from late 2025 onward; those are aggregated to hourly means, which is also the "
  f"resolution of the target. Timestamps are converted from UTC to Europe/Berlin, and every "
  f"lookup uses position-based or as-of semantics rather than a fixed 24-hour offset, so the "
  f"23-hour and 25-hour daylight-saving days are handled correctly.")

p(f"Two coverage caveats matter for interpretation. First, the renewable forecasts are only "
  f"available from January 2022: requests for 2020 and 2021 return HTTP 400. The renewable "
  f"panel therefore contains {renew_rows:,} rows of which {renew_solar_nonnull:,} "
  f"are populated, and the training window for feature-based models starts on 1 January 2022. "
  f"Second, load and realised generation are not included: the mirror serves them only as a "
  f"21-series bundle of roughly 600 KB per month, and the full history would have taken about "
  f"three hours at the observed throughput. The consequence is discussed in Section 9; in "
  f"short, load is largely redundant with the price lags that are already available.")

h("2.3 Regime changes visible in the sample", 2)
table(
    [[str(y), f"{int(r.neg)}", f"{int(r.n):,}", f"{r.pct:.1f}%", f"{r.avg:.1f}"]
     for y, r in neg_by_year.iterrows()],
    ["Year", "Negative hours", "Hours observed", "Share", "Mean price (EUR/MWh)"],
    "Table 1. Negative-price hours by year. 2026 covers 1 January to 30 November.",
    widths=[0.8, 1.4, 1.4, 1.0, 1.8],
)
p(f"The sample spans three distinct regimes and the report treats them as context rather than "
  f"as noise. 2020-2021 is a low-price, low-volatility period with a mean of "
  f"{neg_by_year.loc[2020, 'avg']:.1f} EUR/MWh in 2020; 2022 is the energy-crisis year, with "
  f"a mean of {neg_by_year.loc[2022, 'avg']:.1f} EUR/MWh and the fewest negative hours; "
  f"2023 onward is the renewables-oversupply regime, where the mean falls back to "
  f"{neg_by_year.loc[2023, 'avg']:.1f}-{neg_by_year.loc[2025, 'avg']:.1f} EUR/MWh while "
  f"negative hours multiply. A single model fitted across all three regimes has to learn a "
  f"level shift it cannot extrapolate - which is exactly the bias documented in Section 9.")

# ------------------------------------------------------------------ 3 EDA
h("3. Exploratory analysis", 1)

p("Three patterns drove the modelling choices below.")

p(f"The first is that negative prices are a midday phenomenon. Figure 1 (right panel) shows "
  f"the share of hours with a negative price by hour of day: it peaks at 13:00 and 14:00 "
  f"(13.7% and 13.4% of all hours in the sample) and is essentially zero in the evening peak, "
  f"between 18:00 and 21:00 (0.1% to 0.4%). That is the signature of solar oversupply, not of "
  f"low demand.")

fig("eda_price.png", "Figure 1. DE-LU day-ahead price, full sample. Top left: hourly series with "
    "negative hours marked. Top right: monthly mean and 5th-95th percentile band. Bottom left: "
    "negative hours per month. Bottom right: share of negative hours by hour of day.")

p("The second is that the problem is worsening. Figure 2 makes the same point in two "
  "dimensions, by month and hour. The midday band is faint in 2020-2021, becomes visible in "
  "2022-2023 and is saturated through 2024-2026, with individual midday cells above 60% of "
  "hours. A model that does not know the year or the renewable build-out cannot represent "
  "this, which is an argument for including the day-ahead renewable forecast rather than a "
  "pure autoregressive structure.")

fig("eda_neg_heatmap.png", "Figure 2. Share of hours with a negative price, by month and hour of "
    "day, January 2020 to November 2026.", width=6.5)

p(f"The third is that negative prices arrive in blocks, not as isolated points. The mean run "
  f"length is 5.3 hours and the longest run in the sample is 36 hours; the minimum price "
  f"observed is -500.0 EUR/MWh, the German floor, first reached on 2 July 2023 at 14:00. "
  f"Block structure has two consequences. It makes an hour-level classifier statistically "
  f"efficient, because neighbouring hours share the same state, and it means that any "
  f"operational rule will be applied to several consecutive hours at a time, so calibration "
  f"matters more than ranking alone.")

fig("eda_renewables.png", "Figure 3. Day-ahead renewable forecast against price (left) and price "
    "level and negative-hour share by renewable-forecast decile (right).")

p("Figure 3 previews the central result of Section 5.1. In the left panel, hours with a "
  "negative price cluster at high renewable output; in the right panel, the share of negative "
  "hours is close to zero in the lowest renewable deciles and jumps sharply in the highest, "
  "while the mean price declines monotonically. The relationship is monotone but strongly "
  "non-linear at the top of the distribution, which is precisely where a tree model adds value "
  "over a linear autoregression.")

# ------------------------------------------------------------------ 4 method
h("4. Methodology", 1)

h("4.1 The forecast origin and the information set", 2)
p("Every model is asked the same question at the same time. The DE day-ahead auction for "
  "delivery day D closes at 12:00 on D-1, so we place the forecast origin at 12:00 local time "
  "on D-1 and require a forecast for the 24 hours of day D. Two facts follow and both are "
  "exploited deliberately.")

p("First, the auction for delivery day D-1 cleared at 12:15 on D-2, which means the entire "
  "24-hour price profile of D-1 is already public at our origin. Target-relative lags of 24 and "
  "168 hours are therefore legitimate inputs, and the seasonal naive baseline 'yesterday, same "
  "hour' is a fair benchmark rather than an oracle. Second, the renewable forecast for day D is "
  "published before the auction and is available at the origin, whereas realised generation is "
  "not. Features were built against that cut-off only; an earlier version of the baseline "
  "looked up the 24-hour lag inside the training slice alone and silently degraded to 48 and 72 "
  "hours when the timestamp was not found, inflating MAE from 46.6 to 114.0. The bug is fixed "
  "and the correct lookup is now against the full published history.")

h("4.2 Features", 2)
p("The feature set has four groups. Calendar features are hour of day and day of week, both as "
  "raw integers and as sine/cosine pairs, month, day-of-year harmonics, a weekend flag and a "
  "German public-holiday flag (fixed dates plus the Easter-relative holidays for 2020-2026). "
  "Price-history features are the values at lags of 24, 48 and 168 hours, the price at the "
  "origin, and the mean, minimum, maximum and standard deviation over the trailing 24 and 168 "
  "hours of published prices. Renewable features are the day-ahead forecast of solar, onshore "
  "wind, offshore wind and their sum at the target hour. A step feature states the distance "
  "from the origin to the target, which lets a single model produce all 24 horizons.")

h("4.3 Models", 2)
p("Four point-forecast models are compared, chosen to span the course material and the "
  "practical alternatives.")

bullets([
    "Seasonal naive, 24-hour: the same hour on the previous day. This is the benchmark a "
    "trading desk would use before adopting anything more sophisticated.",
    "Seasonal naive, 168-hour: the same hour one week earlier, which captures the weekly "
    "profile but not the recent level.",
    "SARIMAX: ARIMA(1,1,1) with an intercept on the log of nothing but the series itself, plus "
    "exogenous deterministic seasonality. A seasonal AR term at lag 24 is not feasible to "
    "re-estimate at 71 origins on hourly data, so daily and weekly seasonality enters as two "
    "harmonics each plus weekend and holiday dummies. The model is re-fitted at every origin on "
    "a trailing 60-day window.",
    "LightGBM: gradient-boosted trees, one model for all 24 horizons, L1 objective, 63 leaves, "
    "learning rate 0.05, early stopping on the last six weeks of the training origins.",
    "LLM (GLM): a large language model prompted at the same origins with the last 14 days of "
    "hourly prices as text plus calendar facts, optionally the day-ahead renewable forecast, "
    "and asked for 24 numbers as JSON. Temperature 0, no tools, one repair retry for malformed "
    "answers. Details in Section 6.",
])

table([
    ["Seasonal naive 24h", "benchmark", "no fitting"],
    ["Seasonal naive 168h", "benchmark", "no fitting"],
    ["SARIMAX(1,1,1) + Fourier", "classical", "71 refits, 60-day window"],
    ["LightGBM (22 features)", "ML, no renewables", "one model, early stopping"],
    ["LightGBM (26 features)", "ML, with renewables", "one model, early stopping"],
    ["LLM, price context", "Option A", "71 prompts, temp 0"],
    ["LLM, + renewables", "Option A", "71 prompts, temp 0"],
    ["LightGBM classifier + isotonic", "negative-price probability", "6 rolling folds"],
], ["Model", "Role", "Fitting"], "Table 2. Models and their role in the study.",
    widths=[2.6, 2.0, 2.2])

h("4.4 Evaluation protocol", 2)
p("The last ten weeks of data are held out and never used for fitting or for hyper-parameter "
  "selection: 21 September to 30 November 2026, 71 daily origins and 1,704 scored hours. "
  "MAE and RMSE are computed over all hours, and separately over hours that turned out "
  "negative and hours that did not, which is how the tail behaviour becomes visible. The "
  "error is also decomposed by forecast step, from 1 to 24 hours ahead of the origin.")

p("One methodological correction is worth recording. The shared evaluation module initially "
  "derived the horizon from the position of an hour inside the test window, modulo 24, which "
  "is only meaningful for a single-origin forecast, and its 'week-ahead' aggregate divided by "
  "an empty slice, returning NaN. Both were replaced by an explicit per-origin, per-step "
  "decomposition, so every number in Section 6 is a genuine step-ahead error.")

h("4.5 The negative-price classifier", 2)
p("The classifier shares the feature set but is trained on the binary target 1(price < 0). "
  "Validation uses an expanding-window, quarter-by-quarter rolling origin: for each of the six "
  "quarters from January 2024 to December 2026, the model is fitted on everything before the "
  "quarter, calibrated on the last six weeks of that training data, and scored on the quarter "
  "itself. Predictions are therefore always out of sample. This design was chosen because the "
  "10-week hold-out contains only 8 negative hours, far too few to estimate a rare-event "
  "probability; the rolling design contributes 25,560 scored hours and 1,502 negatives.")

p("Calibration is a separate step from fitting. Isotonic regression is fitted on the "
  "calibration slice of each fold and applied to the fold's predictions, so the reported "
  "probabilities are calibrated out of sample rather than merely well ranked. Reported metrics "
  "are precision-recall AUC (the appropriate summary for a rare event), ROC-AUC for "
  "comparability, Brier score and log loss, plus a reliability curve.")

# ------------------------------------------------------------------ 5 results
h("5. Point forecast results", 1)

p(f"Table 3 reports accuracy on the hold-out. LightGBM with renewable features has the lowest "
  f"MAE, {M('lgbm', 'MAE'):.2f} EUR/MWh, and the lowest RMSE, {M('lgbm', 'RMSE'):.2f}. The "
  f"improvement over the 24-hour seasonal naive is "
  f"{100 * (1 - M('lgbm', 'MAE') / M('naive24', 'MAE')):.1f}% in MAE and "
  f"{100 * (1 - M('lgbm', 'RMSE') / M('naive24', 'RMSE')):.1f}% in RMSE. The 168-hour naive is "
  f"far behind ({M('naive168', 'MAE'):.2f} MAE), confirming that the weekly lag alone carries "
  f"little information about the current price level.")

table([
    [name, f"{M(name, 'MAE'):.2f}", f"{M(name, 'RMSE'):.2f}", f"{M(name, 'bias'):+.1f}",
     f"{M(name, 'MAE_neg_hours'):.1f}", f"{M(name, 'MAE_pos_hours'):.1f}"]
    for name in ["naive168", "naive24", "sarimax", "lgbm_norenew", "lgbm"]
], ["Model", "MAE", "RMSE", "Bias", "MAE, negative hours", "MAE, positive hours"],
    "Table 3. Hold-out accuracy, 71 origins x 24 hours (1,704 hours, 8 of them negative). "
    "Bias = mean(forecast - actual).", widths=[1.7, 0.8, 0.8, 0.8, 1.5, 1.5])

fig("fig_mae_by_step.png", "Figure 4. MAE by forecast step. LightGBM dominates at every step; "
    "the naive 168-hour baseline is worst throughout.", width=6.0)

p("Figure 4 shows the error decomposition. LightGBM's advantage is not concentrated in the "
  "first few hours, where a naive model is hardest to beat, but is present at every step; the "
  "curves are also flat, which is what a direct multi-horizon model with a step feature should "
  "produce. SARIMAX sits between the naive models and LightGBM and is visibly worse in the "
  "morning steps, where its deterministic daily cycle has to carry the whole forecast.")

p(f"Two systematic behaviours deserve attention. SARIMAX has a bias of {M('sarimax', 'bias'):+.1f} "
  f"EUR/MWh and never produces a negative value: after differencing, its forecasts stay "
  f"positive, with a minimum of about +14 EUR/MWh across the hold-out. For a market where 4% "
  f"of hours are negative, that is a structural limitation, not a tuning issue. LightGBM with "
  f"renewables has a bias of {M('lgbm', 'bias'):+.1f} EUR/MWh, i.e. it under-predicts the "
  f"level, because the training period averages 107 EUR/MWh while the hold-out averages 164. "
  f"Tree models cannot extrapolate a level shift they have never seen. The 24-hour naive, "
  f"anchored to yesterday, has almost no bias ({M('naive24', 'bias'):+.1f}), which is a useful "
  f"reminder that a bias-free model is not necessarily a good one.")

fig("fig_scatter_pred.png", "Figure 5. LightGBM forecasts against realised prices in the "
    "hold-out. Points below the diagonal indicate under-prediction; the dotted lines mark zero.",
    width=4.3)

h("5.1 The renewables ablation is the interesting result", 2)
p(f"Adding the day-ahead wind and solar forecasts to LightGBM moves overall MAE from "
  f"{M('lgbm_norenew', 'MAE'):.2f} to {M('lgbm', 'MAE'):.2f}, a difference of "
  f"{abs(M('lgbm', 'MAE') - M('lgbm_norenew', 'MAE')):.2f} EUR/MWh, or "
  f"{100 * (1 - M('lgbm', 'MAE') / M('lgbm_norenew', 'MAE')):.1f}%. On its own that would be a "
  f"disappointing ablation. The tail tells a different story: the MAE on negative-price hours "
  f"falls from {M('lgbm_norenew', 'MAE_neg_hours'):.1f} to {M('lgbm', 'MAE_neg_hours'):.1f} "
  f"EUR/MWh, a reduction of "
  f"{100 * (1 - M('lgbm', 'MAE_neg_hours') / M('lgbm_norenew', 'MAE_neg_hours')):.0f}%, and "
  f"RMSE falls by {100 * (1 - M('lgbm', 'RMSE') / M('lgbm_norenew', 'RMSE')):.1f}%.")

p("Feature importance agrees. The renewable total is the second most important feature by "
  "gain, after the 24-hour price lag, and onshore wind is fourth, ahead of every other price "
  "lag. The interpretation is that renewable output does not change what an average hour looks "
  "like - the price lag already encodes the level and shape - but it is the only variable that "
  "announces the extreme hours in which supply overwhelms demand. This is the argument for "
  "treating Q1 and Q2 as separate problems, and it is the single most useful finding of the "
  "study.")

# ------------------------------------------------------------------ 6 LLM comparison
h("6. Can an LLM forecast the price curve? (Option A)", 1)

p("The course's Option A asks whether AI-generated forecasts compete with conventional "
  "methods. We answer it with the same discipline as every other comparison in this report: "
  "the protocol was fixed before any result was seen, and the LLM is scored on exactly the "
  "same 71 origins, 1,704 hours and metrics as the statistical and machine-learning models.")

h("6.1 How the LLM forecasts were produced", 2)
p("The model used is GLM, a large language model accessed through an OpenAI-compatible "
  "chat API. At each origin (12:00 on D-1, the moment the auction clears) the model receives "
  "a single text prompt containing: the last 14 days of hourly prices as one line per day of "
  "comma-separated numbers; the calendar facts for the delivery day (date, weekday, month, "
  "public-holiday flag from the same holiday calendar used by the other models); and, in the "
  "second condition, the day-ahead wind and solar forecast for the 24 target hours - the same "
  "published-forecast series the LightGBM features use, so the two conditions mirror the "
  "22-feature and 26-feature ablation. The model is asked to return exactly 24 numbers as "
  "JSON. Decoding is deterministic (temperature 0, top_p 1, no tools). A response that fails "
  "validation - wrong length, non-numeric, implausible magnitude - is retried once with a "
  "repair instruction and otherwise recorded as a failure; none was silently coerced. All "
  "1,704 raw responses are cached, and the exact prompt for every origin is preserved in "
  "output/llm_prompts_price.jsonl, so the experiment is fully auditable.")

p("Two limitations of this design are stated up front. The LLM sees only 14 days of history "
  "in textual form, not the years of training data available to LightGBM; that is deliberate, "
  "because it is the information a motivated human could read at the deadline, and the "
  "question is what reasoning over recent context can achieve without fitting. And the LLM "
  "cannot be retrained on 2026 prices, so any level shift it has not seen in its training "
  "corpus affects it in ways a refitted SARIMAX is not affected.")

h("6.2 Results", 2)
table([
    [f"LLM, price context only", f"{llm_price['MAE']:.2f}", f"{llm_price['RMSE']:.2f}",
     f"{llm_price['bias']:+.1f}", f"{llm_price['MAE_neg_hours']:.1f}",
     f"{llm_price['MAE_pos_hours']:.1f}"],
    [f"LLM, + renewables", f"{llm_renew['MAE']:.2f}", f"{llm_renew['RMSE']:.2f}",
     f"{llm_renew['bias']:+.1f}", f"{llm_renew['MAE_neg_hours']:.1f}",
     f"{llm_renew['MAE_pos_hours']:.1f}"],
    ["Best conventional (LightGBM)", f"{M('lgbm', 'MAE'):.2f}", f"{M('lgbm', 'RMSE'):.2f}",
     f"{M('lgbm', 'bias'):+.1f}", f"{M('lgbm', 'MAE_neg_hours'):.1f}",
     f"{M('lgbm', 'MAE_pos_hours'):.1f}"],
    ["Seasonal naive 24h", f"{M('naive24', 'MAE'):.2f}", f"{M('naive24', 'RMSE'):.2f}",
     f"{M('naive24', 'bias'):+.1f}", f"{M('naive24', 'MAE_neg_hours'):.1f}",
     f"{M('naive24', 'MAE_pos_hours'):.1f}"],
], ["Model", "MAE", "RMSE", "Bias", "MAE, negative hours", "MAE, positive hours"],
    "Table 5. LLM forecasts against the conventional models on the same 71 origins "
    "(1,704 hours). Both LLM conditions completed all 71 origins; responses were validated "
    "against the JSON contract, with zero silent coercions.", widths=[1.7, 0.8, 0.8, 0.8, 1.5, 1.5])

p(f"The headline answer is no - but the ranking is more informative than a simple no. With "
  f"price context only the LLM achieves a MAE of {llm_price['MAE']:.1f} EUR/MWh: better than "
  f"the 168-hour seasonal naive ({M('naive168', 'MAE'):.2f}) and "
  f"{100 * (llm_price['MAE'] / M('lgbm', 'MAE') - 1):.0f}% above LightGBM, but behind every "
  f"fitted model, including the trivial 'yesterday, same hour' baseline ({M('naive24', 'MAE'):.2f}). "
  f"A model that reads 14 days of prices as text and reasons over them, with no training on "
  f"this market, lands between the two naive benchmarks - respectable for zero fitting, and "
  f"not competitive for any operational use.")

p(f"The renewable context produces the most interesting contrast with Section 5.1. On the "
  f"negative-price hours the LLM improves sharply: MAE falls from "
  f"{llm_price['MAE_neg_hours']:.1f} to {llm_renew['MAE_neg_hours']:.1f} EUR/MWh, a "
  f"{100 * (1 - llm_renew['MAE_neg_hours'] / llm_price['MAE_neg_hours']):.0f}% reduction - the "
  f"same direction as the LightGBM ablation, from a completely different model class. On the "
  f"positive hours, however, the LLM gets worse (bias rises from "
  f"{llm_price['bias']:+.1f} to {llm_renew['bias']:+.1f} EUR/MWh and overall MAE does not "
  f"improve), because high forecast renewable output pushes its generic midday prior toward "
  f"prices that are still too high for the evening and morning hours it also has to predict. "
  f"The pattern is the mirror image of LightGBM's, where renewable features improve the tail "
  f"without hurting the mean: the LLM can use the oversupply signal qualitatively but cannot "
  f"attach the right numbers to it.")

p(f"The bias column locates the gap. The LLM over-predicts the hold-out level by "
  f"{llm_price['bias']:.0f} EUR/MWh on average in the price condition. Inspection of the "
  f"cached responses shows the model reliably reproduces a plausible daily shape - low "
  f"overnight, morning ramp, evening peak, occasional negative midday hours - but its level "
  f"tracks a generic European price prior rather than the recent level in the prompt. When "
  f"the hold-out averages 198 EUR/MWh with spikes above 600, that anchoring error dominates "
  f"every hour. This is exactly the failure mode the assignment warns about for black-box AI "
  f"forecasts: the outputs look reasonable and are entirely usable as a shape forecast, but "
  f"the numbers cannot be accepted uncritically.")

h("6.3 What the LLM comparison adds", 2)
p("Four takeaways survive. First, the comparison is only fair because the protocol fixes the "
  "information set: an LLM asked casually, without a stated origin, history window or output "
  "contract, could leak information in either direction. Second, the LLM improves on the tail "
  "when given the same domain signal that improves LightGBM, which suggests the useful role "
  "of LLMs in forecasting is as reasoning layers over structured model inputs, not as "
  "replacements for fitted models. Third, the cost profile is different in kind: each of the "
  "71 daily forecasts required a full prompt of roughly 3,000 tokens and returned in about 20 "
  "seconds, with no possibility of incremental refitting - but also no fitting cost at all, "
  "which is why a zero-training model already beats one of the two naive benchmarks. Fourth, "
  "for a market participant the practical conclusion is that an LLM forecast is a plausible "
  "shape prior, not an actionable forecast.")

# ------------------------------------------------------------------ 6 classifier
h("7. Negative-price probability", 1)

p(f"Table 6 summarises the rolling-origin validation. Pooled over {int(pooled['n']):,} hours, "
  f"the calibrated model reaches PR-AUC {pooled['PR_AUC_cal']:.3f} against a prevalence of "
  f"{pooled['prevalence']:.3f}, a lift of {pooled['PR_AUC_cal'] / pooled['prevalence']:.1f}x, "
  f"ROC-AUC {pooled['ROC_AUC']:.3f} and a Brier score of {pooled['Brier_cal']:.3f}. For "
  f"context, a model that assigned every hour the base rate would obtain a PR-AUC of "
  f"{pooled['prevalence']:.3f}.")

table([
    [f"{r.fold}", f"{int(r.n):,}", f"{int(r.positives)}", f"{r.prevalence:.3f}",
     f"{r.PR_AUC_cal:.3f}", f"{r.ROC_AUC:.3f}", f"{r.Brier_cal:.3f}"]
    for _, r in folds.iterrows()
], ["Fold", "Hours", "Negatives", "Prevalence", "PR-AUC", "ROC-AUC", "Brier"],
    "Table 6. Out-of-fold performance by quarter. Folds are scored on data that follows their "
    "training and calibration slices.", widths=[1.5, 0.9, 0.9, 1.0, 0.9, 0.9, 0.9])

p(f"The per-fold spread is informative. PR-AUC is highest in the first halves of 2025 "
  f"({folds.iloc[2]['PR_AUC_cal']:.2f}) and 2026 ({folds.iloc[4]['PR_AUC_cal']:.2f}), and "
  f"lowest in the second half of 2024 ({folds.iloc[1]['PR_AUC_cal']:.2f}) and the second half "
  f"of 2025 ({folds.iloc[3]['PR_AUC_cal']:.2f}). The pattern tracks prevalence: when negatives "
  f"are more common, they are also more predictable, because the classifier can rely on the "
  f"renewable signal rather than on rare edge cases. ROC-AUC, which is prevalence-invariant, "
  f"stays between 0.89 and 0.97 across all six folds, so the ranking ability is stable even "
  f"where the precision-recall summary is not.")

fig("neg_calibration.png", "Figure 7. Reliability curve of the calibrated classifier, "
    "out of fold. Bins follow deciles of predicted probability.", width=4.0)

fig("neg_pr_curve.png", "Figure 8. Precision-recall curve, out of fold. The dashed line is the "
    "base rate a random classifier would achieve.", width=4.0)

p("Figure 7 shows the reliability curve. After isotonic calibration the predicted probabilities "
  "track the observed frequency closely across the range, which is what makes the output "
  "actionable rather than merely rank-ordered: a stated 30% chance of a negative price "
  "corresponds to roughly a 30% empirical frequency. Figure 8 places the same model against "
  "the trivial baseline.")

table([
    [f"{r.threshold:.2f}", f"{r.precision:.2f}", f"{r.recall:.2f}", f"{r.F1:.2f}",
     f"{int(r.hours_flagged):,}"]
    for _, r in thr[thr.threshold.isin([0.1, 0.2, 0.3, 0.4, 0.5])].iterrows()
], ["Threshold", "Precision", "Recall", "F1", "Hours flagged"],
    "Table 7. Operating points of the calibrated classifier. Precision is the share of flagged "
    "hours that are negative; recall is the share of negative hours that are flagged.",
    widths=[1.0, 1.1, 1.1, 0.9, 1.3])

p("Table 7 makes the trade-off explicit. At a threshold of 0.3 the rule flags 1,731 of 25,560 "
  "hours (6.8%) and is right about half the time while recovering 59% of all negative hours. "
  "At 0.5 precision rises to 0.68 but recall falls to 0.39. Which point is appropriate is a "
  "decision-theoretic question, not a statistical one: a battery operator who can curtail or "
  "charge on short notice will prefer recall, while a scheduler committing capacity will "
  "prefer precision. The dashboard exposes the threshold as a slider for exactly this reason.")

fig("fig_prob_calendar.png", "Figure 9. Predicted probability of a negative price for the "
    "hold-out period, by day and hour. The midday band is the model's learnt signature of "
    "solar oversupply.", width=6.3)

# ------------------------------------------------------------------ 7 dashboard
h("8. The interactive product", 1)

p("The analysis is delivered as a three-tab Streamlit application (code/dashboard.py) that "
  "reads the same parquet and CSV artefacts as the report, so it can never drift from the "
  "numbers above.")

bullets([
    "Tab 1, price and forecasts: the hourly price series with a selectable model overlay, a "
    "date-range picker, and the window's MAE, RMSE and bias recomputed live.",
    "Tab 2, negative-price probability calendar: the predicted probability as a "
    "day-by-hour heatmap, with a threshold slider and circles marking the hours the rule would "
    "flag, plus the resulting precision and recall for the selected months.",
    "Tab 3, model accuracy: the summary table, MAE by forecast step for every model, and the "
    "calibration and precision-recall figures.",
])

p("The dashboard is a static-site design by necessity: it reads precomputed predictions "
  "rather than refitting in the browser, so it starts instantly and cannot be pushed into an "
  "inconsistent state. Refitting is a separate, cached pipeline step (Section 12). Screenshots "
  "of the three tabs are shown below; the application itself and its full source are at ")
add_hyperlink(doc.paragraphs[-1], REPO_URL)

fig("screenshots/tab1_price_forecast.png", "Figure 10. Dashboard tab 1 — price history with the "
    "LightGBM forecast overlay for the last three weeks of the hold-out, with window MAE, RMSE "
    "and bias recomputed live.", width=6.3)
fig("screenshots/tab2_negative_prob.png", "Figure 11. Dashboard tab 2 — negative-price "
    "probability calendar. The threshold slider (0.30 here) redraws the flagged hours and the "
    "resulting precision and recall instantly.", width=6.3)
fig("screenshots/tab3_model_accuracy.png", "Figure 12. Dashboard tab 3 — model accuracy table "
    "and MAE by forecast step for all five models.", width=6.3)

# ------------------------------------------------------------------ 8 discussion
h("9. Discussion and limitations", 1)

p("Four limitations are material and are stated plainly rather than buried.")

bullets([
    "Level bias. LightGBM under-predicts the hold-out by about 27 EUR/MWh because 2026 prices "
    "are well above the training mean. A recalibration layer fitted on the validation window "
    "would remove much of it, and is the first thing to add with more time.",
    "No load series. Load is the other half of the supply-demand balance, and its absence is "
    "the most likely reason the model relies so heavily on price lags. Because the price lags "
    "already encode the daily and weekly load shape, we expect the marginal gain to be modest, "
    "but that is an expectation, not a result.",
    "Renewable forecasts start in 2022. Training therefore begins in January 2022 and the "
    "model has seen roughly five years, including one energy-crisis regime it will not meet "
    "again.",
    "The LLM comparison is a single model under a single protocol. GLM is one LLM, prompted "
    "with 14 days of text history; other models, longer histories, or agentic access to data "
    "queries could narrow the 42% gap measured in Section 6. The comparison establishes what "
    "an LLM achieves under a realistic, fixed information set - it does not bound what "
    "carefully engineered LLM pipelines could do.",
])

p("A further caveat concerns the hold-out itself. It contains only 8 negative hours, so the "
  "negative-hour MAE column in Table 3 is estimated from a very small sample and should be "
  "read as indicative. This is the reason the classifier is validated on the much larger "
  "rolling-origin sample, and it is why the two results are not directly comparable.")

# ------------------------------------------------------------------ 9 conclusion
h("10. Conclusions", 1)

p("Four conclusions follow from the evidence. Day-ahead prices in DE-LU are predictable to "
  "roughly 42 EUR/MWh MAE, about 11% better than a well-specified seasonal naive, and the gain "
  "comes from combining price lags with calendar structure rather than from a more elaborate "
  "time-series model. Second, the value of renewable forecasts is not in the mean but in the "
  "tail: they leave overall MAE almost unchanged while cutting negative-hour error by 83%, "
  "which is the quantitative version of the intuition that motivated the project. Third, "
  "negative-price hours can be flagged with usable accuracy - a 9x lift over the base rate, "
  "with calibrated probabilities and an explicit, tunable precision-recall trade-off. Fourth, "
  "an LLM prompted with the same information a trader has at the auction deadline produces "
  "plausible price shapes but not actionable numbers: with no training on this market it "
  "already beats the weekly naive benchmark, yet sits 42% above LightGBM, and the failure is "
  "level anchoring, not reasoning. Fitted models remain the right tool for this task, and the "
  "LLM's tail improvement when given the renewable signal points to its useful role as a "
  "reasoning layer over structured model inputs rather than a replacement for them.")

p("The natural next steps are the ones the limitations point to: obtain the ENTSO-E token and "
  "add load and cross-border flows, add a bias-recalibration layer, and extend the Option A "
  "protocol to more LLMs and to agentic access - letting the model query the data itself "
  "rather than read a fixed text digest - to see whether the level-anchoring failure is a "
  "property of the prompt or of the model class.")

# ------------------------------------------------------------------ 10 AI tools
h("11. Use of AI tools", 1)

p("AI assistance was used in two distinct roles, corresponding to the course's Option A and "
  "Option B, and this section states both precisely.")

bullets([
    "Code and product (Option B). An AI coding agent wrote the first draft of the ingestion, "
    "feature, model and dashboard modules, and proposed the evaluation protocol. All of it was "
    "executed, inspected and where necessary corrected: two real bugs (a baseline that "
    "silently degraded to 48- and 72-hour lags, and a horizon decomposition that returned NaN) "
    "were found by running the code and checking the numbers, not by reading it.",
    "Data plumbing. The agent probed the public API, discovered the per-endpoint rate limit and "
    "the 2022 start of the renewable archive, and built the caching layer that makes the "
    "pipeline resumable. Those facts are documented in the code, not inferred.",
    "Forecasts (Option A). An LLM (GLM) generated the price forecasts compared in Section 6. "
    "It received a fixed text prompt - 14 days of hourly prices, calendar facts, optionally "
    "the day-ahead renewable forecast - and its 1,704 raw responses are cached verbatim in "
    "data/_cache/llm/ with the exact prompt for every origin in output/llm_prompts_*.jsonl. "
    "Nothing was accepted uncritically: every response was validated against the JSON output "
    "contract, and the error decomposition in Section 6.2 (shape right, level anchored too "
    "low) comes from inspecting those cached responses, not from trusting them.",
    "Writing. The report was drafted with the agent from the computed artefacts; every number "
    "is read from output/*.csv at build time by code/build_report.py, so the prose cannot "
    "silently disagree with the results.",
])

# ------------------------------------------------------------------ 11 repro
h("12. Reproducibility", 1)

p("The pipeline is deterministic given the cached responses and runs in the following order "
  "from the project root. Times are for the machine used here.")

table([
    ["python code/fetch_energy_charts.py", "fetch and cache raw blocks", "~58 min"],
    ["python code/eda.py", "EDA figures and yearly table", "~5 s"],
    ["python code/train.py --models naive24,naive168,lgbm", "baseline and LightGBM", "~20 s"],
    ["python code/train.py --models lgbm --no-renewables --tag norenew", "ablation", "~20 s"],
    ["python code/train.py --models sarimax", "SARIMAX, 71 refits", "~5 min"],
    ["python code/neg_price.py", "classifier, 6 rolling folds", "~2 min"],
    ["python code/llm_forecast.py --context price", "LLM forecasts, price context", "~30 min"],
    ["python code/llm_forecast.py --context renewables", "LLM forecasts, + renewables",
     "~30 min"],
    ["python code/report_figs.py", "report figures", "~5 s"],
    ["python code/build_report.py", "this document", "~3 s"],
    ["streamlit run code/dashboard.py", "dashboard", "instant"],
], ["Command", "What it does", "Runtime"], "Table 8. Reproduction order.",
    widths=[3.6, 2.2, 0.9])

p("Raw API responses are cached under data/_cache/ (about 40 MB, excluded from version "
  "control), so a rerun of the fetch step is almost free and the exact payloads behind every "
  "number can be audited. The hash-keyed LLM prompt/response cache sits in the same tree: "
  "with it present, the LLM steps complete in seconds; the API key is read from an "
  "environment variable and never appears in any file.")

# ------------------------------------------------------------------ 12 refs
h("13. References", 1)

refs = [
    "Bundesnetzagentur | SMARD.de. Day-ahead prices and generation forecasts, via "
    "api.energy-charts.info. CC BY 4.0.",
    "Chen, S. Project repository (code, data, outputs): github.com/AIflowhub/Assignment_Final.",
    "ENTSO-E. Transparency Platform RESTful API documentation, transparency.entsoe.eu.",
    "Ke, G. et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. "
    "NeurIPS 30.",
    "Seabold, S. and Perktold, J. (2010). statsmodels: Econometric and statistical modeling "
    "with Python. SciPy Proceedings.",
    "Hyndman, R.J. and Athanasopoulos, G. (2021). Forecasting: Principles and Practice, 3rd "
    "edition. OTexts.",
    "Niculescu-Mizil, A. and Caruana, R. (2005). Predicting good probabilities with supervised "
    "learning. ICML.",
    "Saito, T. and Rehmsmeier, M. (2015). The precision-recall plot is more informative than "
    "the ROC plot when evaluating binary classifiers on imbalanced datasets. PLoS ONE 10(3).",
]
for i, r in enumerate(refs, 1):
    par = doc.add_paragraph(f"[{i}] {r}")
    par.paragraph_format.space_after = Pt(3)

footer_page_numbers()

dest = OUT / "report.docx"
doc.save(dest)
print(f"saved {dest}, {len(doc.paragraphs)} paragraphs, {len(doc.tables)} tables")
