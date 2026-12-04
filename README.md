# UAV Battery Health Prediction

Data mining course project: predict UAV battery state of health (SOH) and state of
charge (SOC), classify battery state, and discover battery health groups with
unsupervised clustering.

Repository: https://github.com/yms300/uav-battery-health

## Dataset

UAV Battery SOC/SOH Monitoring Dataset
([Kaggle](https://www.kaggle.com/datasets/colabsss/uav-battery-soc-and-soh-monitoring-dataset)).

- 15,000 records, 37 columns
- Continuous targets: `soc_pct`, `soh_pct`
- Labeled state: `battery_state_category` (Low_SOC, Moderate, Healthy_High_SOC, Aging, Degraded)
- 3 battery chemistries, 7 flight phases, 3 operation modes
- No missing values and no duplicate rows

## Methods

- **EDA** — distributions, correlations, feature relationships
- **Regression** — predict SOH with Linear Regression, Random Forest, Gradient Boosting and a Stacking ensemble
- **Classification** — predict battery state with Logistic Regression, Random Forest and Gradient Boosting
- **Clustering** — K-Means on degradation signals, with K chosen by the elbow method and silhouette score

## Results

| Task | Best model | Metric |
| --- | --- | --- |
| SOH regression | Stacking ensemble | R² 0.923, RMSE 2.20%, MAE 1.75% |
| Battery state classification | Gradient Boosting | Accuracy 94.7%, macro-F1 0.77 |
| Health clustering | K-Means (K=2) | Silhouette 0.55 |

Clustering separates a **healthy group** (SOH ≈ 93%, ~251 cycles) from an
**aging group** (SOH ≈ 80%, ~749 cycles).

## Reproduce

```bash
pip install -r requirements.txt
python analysis.py
```

`analysis.py` writes figures to `figures/` and a metric summary to
`results/summary.json`.

## Files

- `analysis.py` — full pipeline (EDA, regression, classification, clustering)
- `data/` — dataset
- `figures/` — generated charts
- `results/` — metric summary and cluster profiles
- `report_icml/` — report source (Markdown, CSS, figures)
- `generate_speech_pdf.py` — speech-script PDF generator
- `generate_speech_pdf_7min.py` — expanded 7-8 minute script generator
- `output/UAV_Battery_Health_Prediction_v6.pptx` — final 9-slide presentation
- `output/UAV_Battery_Health_Report_v9.pdf` — 8-page project report
- `output/UAV_Battery_Speech_Script.pdf` — 10-page speech script (one page per slide plus Q&A)
- `output/UAV_Battery_Speech_Script_7min.pdf` — expanded 7-8 minute speech script
