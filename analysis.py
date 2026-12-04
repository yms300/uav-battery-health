"""UAV battery SOC/SOH analysis: EDA, regression, classification, clustering.

Reproducible pipeline for the course project. Run with the bundled Python:
    python analysis.py
"""

import json
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler


ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data", "UAV_Battery_SOC_SOH_Dataset.csv")
FIG = os.path.join(ROOT, "figures")
RESULTS = os.path.join(ROOT, "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RESULTS, exist_ok=True)

RANDOM_STATE = 42

# Operational and aging signals used by the models. Direct target proxies
# (soc_pct, soh_pct, depth_of_discharge_pct) are intentionally excluded.
MODEL_FEATURES = [
    "cycle_count",
    "nominal_capacity_ah",
    "voltage_v",
    "current_a",
    "temperature_c",
    "charge_capacity_ah",
    "discharge_capacity_ah",
    "charge_time_min",
    "discharge_time_min",
    "energy_consumed_wh",
    "payload_weight_kg",
    "altitude_m",
    "flight_speed_mps",
    "ambient_temperature_c",
    "humidity_pct",
    "internal_resistance_mohm",
    "power_w",
    "c_rate",
    "coulombic_efficiency_pct",
    "energy_efficiency_pct",
    "capacity_fade_pct",
    "resistance_growth_pct",
    "voltage_drop_v",
    "cell_voltage_min_v",
    "cell_voltage_max_v",
    "cell_voltage_imbalance_mv",
    "temperature_rise_rate",
]

CLUSTER_FEATURES = [
    "cycle_count",
    "internal_resistance_mohm",
    "capacity_fade_pct",
    "resistance_growth_pct",
    "coulombic_efficiency_pct",
    "energy_efficiency_pct",
]

HEATMAP_FEATURES = [
    "cycle_count",
    "voltage_v",
    "current_a",
    "temperature_c",
    "internal_resistance_mohm",
    "power_w",
    "c_rate",
    "energy_efficiency_pct",
    "capacity_fade_pct",
    "resistance_growth_pct",
    "voltage_drop_v",
    "soc_pct",
    "soh_pct",
]


def main():
    df = pd.read_csv(DATA)
    summary = {}

    # ------------------------------------------------------------------ EDA
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(df["soc_pct"], bins=40, color="#3b7dd8", alpha=0.85)
    axes[0].set_title("State of Charge (SOC) distribution")
    axes[0].set_xlabel("SOC (%)")
    axes[1].hist(df["soh_pct"], bins=40, color="#e07b39", alpha=0.85)
    axes[1].set_title("State of Health (SOH) distribution")
    axes[1].set_xlabel("SOH (%)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "01_soc_soh_dist.png"), dpi=160)
    plt.close(fig)

    corr = df[HEATMAP_FEATURES].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
        square=True, cbar_kws={"shrink": 0.8}, ax=ax,
        annot_kws={"size": 8},
    )
    ax.set_title("Correlation between key battery variables")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "02_correlation_heatmap.png"), dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(
        df["cycle_count"], df["soh_pct"], s=8, alpha=0.25,
        c=df["internal_resistance_mohm"], cmap="viridis",
    )
    ax.set_xlabel("Cycle count")
    ax.set_ylabel("SOH (%)")
    ax.set_title("SOH declines with cycle count")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "03_soh_vs_cycle.png"), dpi=160)
    plt.close(fig)

    flight_corr = df.corr(numeric_only=True)["flight_duration_min"].abs().sort_values(
        ascending=False
    )
    summary["flight_duration_max_abs_corr"] = round(
        float(flight_corr.iloc[1]), 3
    )
    summary["n_rows"] = int(len(df))
    summary["n_features"] = int(df.shape[1])

    # ------------------------------------------------------------ Regression
    reg_features = [
        f
        for f in MODEL_FEATURES
        if f not in {"capacity_fade_pct", "resistance_growth_pct"}
    ]
    X = df[reg_features].to_numpy()
    y = df["soh_pct"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05, random_state=RANDOM_STATE
        ),
    }
    models["Stacking Ensemble"] = StackingRegressor(
        estimators=[
            ("rf", RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)),
            ("gb", GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, random_state=RANDOM_STATE)),
        ],
        final_estimator=LinearRegression(),
        cv=5,
        n_jobs=-1,
    )

    reg_metrics = {}
    best_name, best_r2 = None, -np.inf
    for name, model in models.items():
        pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        reg_metrics[name] = {
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, pred))), 3),
            "mae": round(float(mean_absolute_error(y_test, pred)), 3),
            "r2": round(float(r2_score(y_test, pred)), 4),
        }
        if reg_metrics[name]["r2"] > best_r2:
            best_r2 = reg_metrics[name]["r2"]
            best_name = name

    summary["regression"] = {
        "target": "soh_pct",
        "features": len(reg_features),
        "best_model": best_name,
        "metrics": reg_metrics,
    }

    # Actual vs predicted for the best regression model.
    pipe = Pipeline([("scaler", StandardScaler()), ("model", models[best_name])])
    pipe.fit(X_train, y_train)
    pred_test = pipe.predict(X_test)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.scatter(y_test, pred_test, s=8, alpha=0.3, color="#3b7dd8")
    lims = [min(y_test.min(), pred_test.min()), max(y_test.max(), pred_test.max())]
    ax.plot(lims, lims, "r--", lw=2)
    ax.set_xlabel("Actual SOH (%)")
    ax.set_ylabel("Predicted SOH (%)")
    ax.set_title(f"{best_name}: predicted vs actual SOH")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "04_regression_scatter.png"), dpi=160)
    plt.close(fig)

    # Feature importance from a Random Forest fit.
    rf = RandomForestRegressor(
        n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
    ).fit(StandardScaler().fit_transform(X_train), y_train)
    imp = pd.Series(rf.feature_importances_, index=reg_features).sort_values(
        ascending=False
    ).head(10)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    imp.plot.barh(ax=ax, color="#4c8f6c")
    ax.invert_yaxis()
    ax.set_xlabel("Random Forest importance")
    ax.set_title("Top SOH predictors")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "05_feature_importance.png"), dpi=160)
    plt.close(fig)

    # -------------------------------------------------------- Classification
    le = LabelEncoder()
    y_cls = le.fit_transform(df["battery_state_category"])
    X_cls = df[MODEL_FEATURES].to_numpy()
    Xc_train, Xc_test, yc_train, yc_test = train_test_split(
        X_cls, y_cls, test_size=0.2, random_state=RANDOM_STATE, stratify=y_cls
    )

    clf_models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=300, learning_rate=0.05, random_state=RANDOM_STATE
        ),
    }
    clf_metrics = {}
    best_clf, best_f1 = None, -np.inf
    for name, model in clf_models.items():
        pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
        pipe.fit(Xc_train, yc_train)
        pred = pipe.predict(Xc_test)
        acc = accuracy_score(yc_test, pred)
        f1 = f1_score(yc_test, pred, average="macro")
        clf_metrics[name] = {
            "accuracy": round(float(acc), 4),
            "macro_f1": round(float(f1), 4),
        }
        if f1 > best_f1:
            best_f1 = f1
            best_clf = name

    summary["classification"] = {
        "target": "battery_state_category",
        "classes": le.classes_.tolist(),
        "best_model": best_clf,
        "metrics": clf_metrics,
    }

    best_pipe = Pipeline(
        [("scaler", StandardScaler()), ("model", clf_models[best_clf])]
    )
    best_pipe.fit(Xc_train, yc_train)
    cm = confusion_matrix(yc_test, best_pipe.predict(Xc_test))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=le.classes_, yticklabels=le.classes_,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{best_clf} confusion matrix")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "06_confusion_matrix.png"), dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------- Clustering
    Xk = StandardScaler().fit_transform(df[CLUSTER_FEATURES].to_numpy())
    ks = range(2, 9)
    inertia, sil = [], []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(Xk)
        inertia.append(km.inertia_)
        sil.append(silhouette_score(Xk, labels))

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(list(ks), inertia, "o-", color="#3b7dd8", label="Inertia")
    ax1.set_xlabel("Number of clusters (K)")
    ax1.set_ylabel("Inertia")
    ax2 = ax1.twinx()
    ax2.plot(list(ks), sil, "s--", color="#e07b39", label="Silhouette")
    ax2.set_ylabel("Silhouette score")
    ax1.set_title("Elbow method and silhouette score")
    ax1.legend(loc="upper right")
    ax2.legend(loc="center right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "07_elbow_silhouette.png"), dpi=160)
    plt.close(fig)

    k_opt = int(ks[int(np.argmax(sil))])
    km = KMeans(n_clusters=k_opt, random_state=RANDOM_STATE, n_init=10)
    cluster_labels = km.fit_predict(Xk)
    summary["clustering"] = {
        "features": len(CLUSTER_FEATURES),
        "k_opt": k_opt,
        "silhouette": round(float(sil[np.argmax(sil)]), 4),
        "cluster_profile": (
            df.assign(cluster=cluster_labels)
            .groupby("cluster")[
                [
                    "soh_pct",
                    "cycle_count",
                    "internal_resistance_mohm",
                    "capacity_fade_pct",
                    "soc_pct",
                ]
            ]
            .mean()
            .round(2)
            .to_dict(orient="index")
        ),
    }

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    Xk2 = pca.fit_transform(Xk)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sc = ax.scatter(Xk2[:, 0], Xk2[:, 1], c=cluster_labels, s=6, alpha=0.5, cmap="tab10")
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    ax.set_title(f"Operating regimes found by K-Means (K={k_opt})")
    fig.colorbar(sc, ax=ax, label="Cluster")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "08_cluster_pca.png"), dpi=160)
    plt.close(fig)

    # Cluster profile: mean of key variables per cluster.
    profile = (
        df.assign(cluster=cluster_labels)
        .groupby("cluster")[
            [
                "soh_pct",
                "cycle_count",
                "internal_resistance_mohm",
                "capacity_fade_pct",
                "soc_pct",
            ]
        ]
        .mean()
        .round(2)
    )
    profile.to_csv(os.path.join(RESULTS, "cluster_profile.csv"))

    summary["class_distribution"] = df["battery_state_category"].value_counts().to_dict()

    with open(os.path.join(RESULTS, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\nFigures written to:", FIG)


if __name__ == "__main__":
    main()
