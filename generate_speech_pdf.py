"""Generate a one-slide-per-page speech script PDF for the UAV battery deck."""

import os

from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


OUT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "output",
    "UAV_Battery_Speech_Script.pdf",
)

NAVY = HexColor("#1E4072")
ORANGE = HexColor("#E67E22")
INK = HexColor("#1F2329")
MUTED = HexColor("#5A6473")
LIGHT = HexColor("#F0F5FB")
RULE = HexColor("#D9E2EC")

FONT_DIR = r"C:\Windows\Fonts"
pdfmetrics.registerFont(TTFont("ScriptSans", os.path.join(FONT_DIR, "arial.ttf")))
pdfmetrics.registerFont(TTFont("ScriptSans-Bold", os.path.join(FONT_DIR, "arialbd.ttf")))
pdfmetrics.registerFont(TTFont("ScriptSans-Italic", os.path.join(FONT_DIR, "ariali.ttf")))

W, H = A4
M = 54

SLIDES = [
    {
        "no": "1 / 9",
        "title": "Title",
        "time": "0:00 - 0:20",
        "script": (
            "Good morning everyone. My name is Yu Minsen, student ID 202612231021. "
            "My project is UAV Battery Health Prediction. I use regression, "
            "classification, and clustering to estimate battery health and charge state."
        ),
        "cue": "Stand still, smile, and make eye contact. Do not rush your name.",
    },
    {
        "no": "2 / 9",
        "title": "Dataset Overview: UAV Battery Records",
        "time": "0:20 - 0:50",
        "script": (
            "The dataset is a public UAV battery monitoring dataset from Kaggle. "
            "It contains fifteen thousand records and thirty-seven columns, with no "
            "missing values and no duplicates. The two main targets are state of charge, "
            "SOC, and state of health, SOH. Each record also has a five-class battery "
            "state label. One important feature of this data is imbalance: the Low-SOC "
            "class is about sixty-nine percent of all records."
        ),
        "cue": "Point to the summary on the left, then gesture to the distribution chart below.",
    },
    {
        "no": "3 / 9",
        "title": "Background and Objectives",
        "time": "0:50 - 1:20",
        "script": (
            "Why does this matter? For a UAV, SOC tells us how much energy is left, "
            "and SOH tells us how much the battery has aged. If we can estimate both "
            "from voltage, current, and temperature, we can plan flights and schedule "
            "maintenance more safely. So I have three goals: predict SOH with regression, "
            "classify the battery state, and find health groups with clustering."
        ),
        "cue": "Count the three goals on your fingers: predict, classify, cluster.",
    },
    {
        "no": "4 / 9",
        "title": "Method and Workflow",
        "time": "1:20 - 1:55",
        "script": (
            "The pipeline has four steps: exploratory analysis, regression, classification, "
            "and clustering. All features are standardized, and I use an eighty-twenty "
            "train-test split. For regression, I compare linear regression, random forest, "
            "gradient boosting, and a stacking ensemble. For classification, I compare "
            "logistic regression, random forest, and gradient boosting. For clustering, "
            "I use K-means and choose K with the elbow method and the silhouette score."
        ),
        "cue": "Gesture across the three colored blocks as you list the methods.",
    },
    {
        "no": "5 / 9",
        "title": "EDA: Aging Drives Battery Health",
        "time": "1:55 - 2:25",
        "script": (
            "Here is the main pattern in the data. SOH falls as cycle count rises, with "
            "a correlation of minus zero point nine six. Internal resistance also has a "
            "strong negative correlation with SOH, about minus zero point nine three. "
            "SOC behaves very differently: most records sit at low charge, so SOC is hard "
            "to predict as a continuous number. I also excluded flight duration, because "
            "it is essentially uncorrelated with the battery signals."
        ),
        "cue": "Point to minus 0.96 and minus 0.93 on the heatmap. Slow down on the numbers.",
    },
    {
        "no": "6 / 9",
        "title": "Regression: SOH Is Predictable",
        "time": "2:25 - 3:10",
        "script": (
            "Now the regression results. The best model is the stacking ensemble, with "
            "an R-squared of zero point nine two three, an RMSE of two point two percent, "
            "and an MAE of one point seven five percent. But the more interesting result "
            "is that linear regression is almost identical: R-squared zero point nine two "
            "three. So the message is not that a complex model is necessary. The message "
            "is that SOH here is driven mainly by cycle count and internal resistance, "
            "and the relationship is close to linear."
        ),
        "cue": "Point to the predicted-versus-actual plot. Pause for one beat after R-squared 0.923.",
    },
    {
        "no": "7 / 9",
        "title": "Classification: 94.7% State Accuracy",
        "time": "3:10 - 3:50",
        "script": (
            "For classification, gradient boosting performs best, with ninety-four point "
            "seven percent accuracy and a macro-F1 of zero point seven seven. Accuracy "
            "alone can be misleading, because the Low-SOC class is very large. Macro-F1 "
            "gives every class equal weight. The Low-SOC class is almost perfectly "
            "separated, with an F1 of zero point nine nine. The hardest class is Degraded: "
            "it has only forty-seven records, so the model often confuses it with Aging."
        ),
        "cue": "Point to the confusion matrix. Emphasize macro-F1, not only accuracy.",
    },
    {
        "no": "8 / 9",
        "title": "Clustering: Two Battery Health Groups",
        "time": "3:50 - 4:30",
        "script": (
            "Finally, clustering. K-means on the degradation signals chooses K equals two, "
            "with a silhouette score of zero point five five. The first group is healthy: "
            "average SOH about ninety-three percent, and about two hundred fifty-one cycles. "
            "The second group is aging: average SOH about eighty percent, and about seven "
            "hundred forty-nine cycles. Their average SOC is almost the same, twenty-two "
            "point eight versus twenty-two point five. So the groups reflect health, not "
            "charge level."
        ),
        "cue": "Point to the two groups. Stress that mean SOC is almost the same.",
    },
    {
        "no": "9 / 9",
        "title": "Conclusion and Future Work",
        "time": "4:30 - 5:00",
        "script": (
            "To conclude, SOH is predictable with an R-squared around zero point nine two. "
            "Battery state can be classified with ninety-four point seven percent accuracy. "
            "And clustering separates healthy batteries from aging batteries. In future "
            "work, I would test this on real flight logs, add remaining-useful-life "
            "prediction, and use cost-sensitive learning for the degraded class. Thank you. "
            "I am happy to take questions."
        ),
        "cue": "Slow down. Thank the audience, then stop and invite questions.",
    },
]

QA = [
    (
        "Why did you exclude flight duration?",
        "It has a maximum correlation of 0.02 with all other features, so it behaves like noise and is not a useful target.",
    ),
    (
        "Why is linear regression as good as stacking?",
        "SOH is almost a linear function of cycle count and internal resistance here, so the tree models add little.",
    ),
    (
        "Why K = 2 and not K = 3?",
        "The silhouette score peaks at K = 2 (0.55). K = 3 gives a meaningful three-tier split but a lower score.",
    ),
    (
        "Why is classification accuracy so high?",
        "The labels are defined by SOC and SOH bands, and Low-SOC is easy to separate. Macro-F1 is lower because Degraded is rare.",
    ),
    (
        "What is the main limitation?",
        "The data look generated or carefully simulated, so this is a clean benchmark, not evidence from real flight data.",
    ),
    (
        "What would you do next?",
        "Test on real flight logs, add remaining-useful-life prediction, and use cost-sensitive learning for Degraded.",
    ),
]


def header(c, label, timing, subtitle):
    c.setFillColor(NAVY)
    c.rect(0, H - 92, W, 92, fill=1, stroke=0)
    c.setFillColor(white)
    c.setFont("ScriptSans-Bold", 13)
    c.drawString(M, H - 40, label)
    c.drawRightString(W - M, H - 40, timing)
    c.setFillColor(HexColor("#DCE6F2"))
    c.setFont("ScriptSans", 8.5)
    c.drawString(M, H - 64, subtitle)


def footer(c, page_no):
    c.setStrokeColor(RULE)
    c.setLineWidth(0.7)
    c.line(M, 44, W - M, 44)
    c.setFillColor(MUTED)
    c.setFont("ScriptSans", 8)
    c.drawString(M, 30, "UAV Battery Health Prediction  |  Speech Script")
    c.drawRightString(W - M, 30, f"{page_no}")


def draw_wrapped(c, text, font, size, leading, x, y, max_width, color):
    c.setFillColor(color)
    c.setFont(font, size)
    lines = simpleSplit(text, font, size, max_width)
    for line in lines:
        c.drawString(x, y, line)
        y -= leading
    return y


def build():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    c = canvas.Canvas(OUT, pagesize=A4)
    c.setTitle("UAV Battery Health Prediction - Speech Script")
    c.setAuthor("Yu Minsen")
    c.setSubject("One-slide-per-page speech script")

    for page_no, slide in enumerate(SLIDES, start=1):
        header(c, f"SLIDE {slide['no']}", slide["time"], "UAV BATTERY HEALTH PREDICTION  |  SPEECH SCRIPT")
        y = H - 138
        c.setFillColor(NAVY)
        c.setFont("ScriptSans-Bold", 21)
        for line in simpleSplit(slide["title"], "ScriptSans-Bold", 21, W - 2 * M):
            c.drawString(M, y, line)
            y -= 26
        c.setStrokeColor(ORANGE)
        c.setLineWidth(3)
        c.line(M, y - 2, M + 54, y - 2)
        y -= 30

        y = draw_wrapped(c, slide["script"], "ScriptSans", 17, 27, M, y, W - 2 * M, INK)
        y -= 14
        c.setFillColor(LIGHT)
        cue_lines = simpleSplit("CUE: " + slide["cue"], "ScriptSans-Italic", 11.5, W - 2 * M - 24)
        box_h = len(cue_lines) * 16 + 20
        c.roundRect(M, y - box_h + 10, W - 2 * M, box_h, 8, fill=1, stroke=0)
        cy = y - 4
        c.setFillColor(MUTED)
        c.setFont("ScriptSans-Italic", 11.5)
        for line in cue_lines:
            c.drawString(M + 12, cy, line)
            cy -= 16

        if y - box_h < 70:
            raise ValueError(f"Slide {page_no} content does not fit on one page")
        footer(c, page_no)
        c.showPage()

    # Q&A page
    header(c, "AFTER SLIDE 9  |  Q&A", "1 MINUTE", "UAV BATTERY HEALTH PREDICTION  |  Q&A PREPARATION")
    y = H - 138
    c.setFillColor(NAVY)
    c.setFont("ScriptSans-Bold", 21)
    c.drawString(M, y, "Q&A Preparation")
    y -= 30
    c.setStrokeColor(ORANGE)
    c.setLineWidth(3)
    c.line(M, y - 2, M + 54, y - 2)
    y -= 28

    for question, answer in QA:
        c.setFillColor(NAVY)
        c.setFont("ScriptSans-Bold", 11.5)
        for line in simpleSplit("Q: " + question, "ScriptSans-Bold", 11.5, W - 2 * M):
            c.drawString(M, y, line)
            y -= 15
        y = draw_wrapped(c, "A: " + answer, "ScriptSans", 11, 15, M, y, W - 2 * M, INK)
        y -= 7

    c.setFillColor(LIGHT)
    c.roundRect(M, 80, W - 2 * M, 64, 8, fill=1, stroke=0)
    c.setFillColor(MUTED)
    c.setFont("ScriptSans", 9.5)
    c.drawString(M + 12, 122, "If you are running late: skip the model list on Slide 4 and the flight-duration sentence on Slide 5.")
    c.drawString(M + 12, 104, "If you have extra time: mention that K = 3 gives a three-tier health split, but K = 2 has the higher silhouette score.")

    footer(c, 10)
    c.showPage()
    c.save()
    print("PDF", OUT)


if __name__ == "__main__":
    build()
