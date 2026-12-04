"""Generate the expanded 7-8 minute, one-page-per-slide speech script."""

import os

import generate_speech_pdf as base


base.OUT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "output",
    "UAV_Battery_Speech_Script_7min.pdf",
)

base.SLIDES = [
    {
        "no": "1 / 9",
        "title": "Title",
        "time": "0:00 - 0:30",
        "script": (
            "Good morning everyone. My name is Yu Minsen, student ID 202612231021. "
            "My project is UAV Battery Health Prediction. I use data mining methods to "
            "estimate two things that matter for every drone flight: how much energy is "
            "left, and how much the battery has aged. I combine exploratory analysis, "
            "regression, classification, and clustering on a public UAV battery dataset."
        ),
        "cue": "Stand still, smile, and make eye contact. Do not rush your name.",
    },
    {
        "no": "2 / 9",
        "title": "Dataset Overview: UAV Battery Records",
        "time": "0:30 - 1:25",
        "script": (
            "Let me start with the data. It comes from a public UAV battery monitoring "
            "dataset on Kaggle. There are fifteen thousand records and thirty-seven columns, "
            "with no missing values and no duplicate rows. The two continuous targets are "
            "state of charge, or SOC, and state of health, or SOH. SOC tells us the remaining "
            "energy as a percentage. SOH tells us how much capacity and power capability the "
            "battery has lost. Each record also has a five-class state label: Low-SOC, "
            "Moderate, Healthy-High-SOC, Aging, and Degraded. The data is strongly imbalanced. "
            "Low-SOC is about sixty-nine percent of all records, while Degraded has only "
            "forty-seven records. That imbalance shapes both the modelling and how we should "
            "read the results. It also means accuracy alone will not be enough."
        ),
        "cue": "Point to the dataset summary, then to the distribution chart below.",
    },
    {
        "no": "3 / 9",
        "title": "Background and Objectives",
        "time": "1:25 - 2:20",
        "script": (
            "Why does this matter? A UAV cannot run out of power in the middle of a mission, "
            "and it cannot safely fly with a battery that has silently lost too much capacity. "
            "If we can estimate SOC and SOH from voltage, current, and temperature, we can plan "
            "flight duration, schedule maintenance, and reduce the risk of in-flight failure. "
            "A battery that looks charged can still be close to the end of its useful life. "
            "The project therefore has three objectives. First, predict SOH with regression. "
            "Second, classify each record into a battery state. Third, use clustering to "
            "discover health groups without using the labels. The last point is important: "
            "clustering asks whether the data forms natural maintenance groups, not just "
            "whether we can reproduce the given labels."
        ),
        "cue": "Count the three objectives on your fingers: predict, classify, cluster.",
    },
    {
        "no": "4 / 9",
        "title": "Method and Workflow",
        "time": "2:20 - 3:20",
        "script": (
            "The pipeline has four stages: exploratory analysis, regression, classification, "
            "and clustering. All numeric features are standardised, and I use an eighty-twenty "
            "train-test split with a fixed random seed. This gives every model exactly the same "
            "inputs, so the comparison is controlled. The classification split is stratified "
            "so every class appears in both partitions. For regression, I compare linear "
            "regression, random forest, gradient boosting, and a stacking ensemble. For "
            "classification, I compare logistic regression, random forest, and gradient "
            "boosting, with balanced class weights where appropriate. For clustering, I use "
            "K-means on degradation signals and choose K with the elbow method and the "
            "silhouette score. I report RMSE, MAE, and R-squared for regression; accuracy and "
            "macro-F1 for classification; and silhouette plus cluster profiles for clustering."
        ),
        "cue": "Gesture across the three method blocks as you list the methods.",
    },
    {
        "no": "5 / 9",
        "title": "EDA: Aging Drives Battery Health",
        "time": "3:20 - 4:15",
        "script": (
            "Here are the main patterns. SOH falls as cycle count rises, with a correlation of "
            "minus zero point nine six. Internal resistance also has a strong negative "
            "correlation with SOH, about minus zero point nine three. Capacity fade and "
            "resistance growth tell the same story. The decline accelerates as the pack "
            "accumulates cycles. SOC behaves differently. Most records sit at "
            "low charge, so SOC is hard to predict as a continuous number, but it works well as "
            "a state label. I also checked flight duration. Its correlation with every other "
            "feature is at most zero point zero two, so it behaves like noise. I therefore "
            "excluded it as a prediction target. That is a data-quality finding, not a "
            "modelling choice."
        ),
        "cue": "Point to minus 0.96 and minus 0.93. Slow down on the numbers.",
    },
    {
        "no": "6 / 9",
        "title": "Regression: SOH Is Predictable",
        "time": "4:15 - 5:25",
        "script": (
            "Here are the regression results. The best model is the stacking ensemble, with "
            "R-squared zero point nine two three, RMSE two point two percentage points, and MAE "
            "one point seven five percentage points. But the most interesting result is that "
            "linear regression is almost identical: R-squared zero point nine two three. "
            "Gradient boosting also reaches zero point nine two three, and random forest is "
            "slightly lower at zero point nine two zero. So the message is not that a complex "
            "ensemble is necessary. The message is that SOH here is driven mainly by cycle count "
            "and internal resistance, and the relationship is close to linear. The "
            "predicted-versus-actual plot follows the diagonal closely. The largest errors are at "
            "the low-SOH end, where there are fewer examples. For maintenance screening, a "
            "typical error of about two points is still practical. This is a useful negative result: "
            "a simple model is enough for this signal."
        ),
        "cue": "Point to the predicted-versus-actual plot. Pause after R-squared 0.923.",
    },
    {
        "no": "7 / 9",
        "title": "Classification: 94.7% State Accuracy",
        "time": "5:25 - 6:25",
        "script": (
            "For classification, gradient boosting performs best, with ninety-four point seven "
            "percent accuracy and a macro-F1 of zero point seven seven. Random forest reaches "
            "eighty-nine point nine percent, and logistic regression eighty-six point six. "
            "Accuracy alone is misleading because Low-SOC is so large. Macro-F1 gives each class "
            "equal weight, so it shows the harder classes. Low-SOC is almost perfectly separated, "
            "with an F1 of zero point nine nine, and Healthy-High-SOC and Aging are also strong. "
            "The weakest class is Degraded. It has only forty-seven records, and in the test set "
            "the model catches only about one in five. Most degraded packs are confused with "
            "Aging. That is a reminder that the metric should match the cost of the error. In a "
            "real maintenance system, that is exactly the error we would need to fix, "
            "using cost-sensitive learning or more examples of the rare class."
        ),
        "cue": "Point to the confusion matrix. Emphasize macro-F1, not only accuracy.",
    },
    {
        "no": "8 / 9",
        "title": "Clustering: Two Battery Health Groups",
        "time": "6:25 - 7:15",
        "script": (
            "Finally, clustering. K-means on the degradation signals chooses K equals two, with "
            "a silhouette score of zero point five five. The first group is healthy: average SOH "
            "about ninety-three percent, and about two hundred fifty-one cycles. The second group "
            "is aging: average SOH about eighty percent, and about seven hundred forty-nine "
            "cycles. The important detail is that their average SOC is almost identical, "
            "twenty-two point eight versus twenty-two point five. So the clusters are not just "
            "separating charged from discharged batteries; they are separating healthy from aged "
            "batteries. That makes the result useful for maintenance planning. I would present "
            "these groups as maintenance tiers, not as precise diagnoses. K equals three "
            "also gives a meaningful healthy, moderate, and severe split, but the silhouette "
            "score is lower, so I report K equals two as the data-driven choice."
        ),
        "cue": "Point to the two groups. Stress that mean SOC is almost the same.",
    },
    {
        "no": "9 / 9",
        "title": "Conclusion and Future Work",
        "time": "7:15 - 8:00",
        "script": (
            "To conclude, SOH is predictable with R-squared around zero point nine two, and the "
            "signal is largely linear. Battery state can be classified with ninety-four point "
            "seven percent accuracy, although the rare Degraded class remains difficult. "
            "Clustering separates healthy from aging batteries, and the groups are not explained "
            "by charge level. The main limitation is that the dataset appears generated or "
            "carefully simulated, with near-deterministic relationships. This is a clean "
            "benchmark, not evidence from real flight data. The most important next step is "
            "external validation. In future work, I would test the "
            "pipeline on real flight logs, add remaining-useful-life prediction with sequence "
            "models, and use cost-sensitive learning for degraded packs. The code and data are on "
            "GitHub. Thank you. I am happy to take questions."
        ),
        "cue": "Slow down, thank the audience, and stop.",
    },
]

_original_draw = base.draw_wrapped


def _draw_compact(c, text, font, size, leading, x, y, max_width, color):
    return _original_draw(c, text, font, 16, 25, x, y, max_width, color)


base.draw_wrapped = _draw_compact

if __name__ == "__main__":
    base.build()
