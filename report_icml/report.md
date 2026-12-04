# 1. Introduction

Unmanned aerial vehicles depend on rechargeable lithium batteries for propulsion, sensing and communication. Two quantities govern how a battery can be used. State of charge (SOC) describes the remaining energy as a percentage of the current capacity. State of health (SOH) describes how much capacity and power capability the battery has lost relative to its nominal condition. An operator who can estimate both quantities can plan mission duration, schedule maintenance, and reduce the risk of an in-flight failure.

Battery management systems measure voltage, current and temperature, but they do not observe SOH or SOC directly. Estimation therefore relies on models that map measurable signals to these hidden states. Physics-based models use equivalent circuits or electrochemical equations and can be accurate when their parameters are known. Data-driven models instead learn the mapping from historical telemetry and can capture nonlinear behaviour without an explicit physical model. Both approaches are active areas of battery research.

Most data-driven studies focus on a single task: predicting SOH, estimating SOC, or classifying a fault. A UAV operator, however, needs several questions answered at once. How healthy is this pack? What charge state is it in? Which packs behave like one another and should be grouped for maintenance? A pipeline that addresses these questions together is more useful than an isolated regression model, and it also exposes how the different tasks relate.

This paper studies a public UAV battery monitoring dataset and builds such a pipeline. The contributions are fourfold.

- We characterise the dataset with exploratory analysis, including distributions, correlations and the relationship between SOH and cycle count.
- We compare linear regression, random forests, gradient boosting and a stacked ensemble for SOH prediction.
- We train and evaluate a five-class battery-state classifier under strong class imbalance, reporting both accuracy and macro-F1.
- We use K-means clustering on degradation signals to discover battery health groups, and we profile the resulting segments.

The main results are a SOH regression R² of 0.923, a battery-state accuracy of 94.7%, and a two-group health segmentation with a silhouette score of 0.55. The analysis also shows that a linear model is competitive with tree ensembles, which suggests that the dominant aging relationships in this dataset are close to linear.

# 2. Related Work

Battery health estimation is commonly divided into model-based and data-driven methods. Model-based approaches describe the cell with equivalent-circuit or electrochemical models and estimate hidden states with observers or Kalman filters. They can be accurate and interpretable, but they require careful parameter identification and can be sensitive to temperature and aging. Data-driven approaches learn from measured data and are attractive when a reliable physical model is unavailable or when large telemetry datasets exist.

For tabular regression, random forests (Breiman, 2001) and gradient boosting (Friedman, 2001) are strong general-purpose baselines. Random forests average many decorrelated decision trees and are robust to irrelevant features. Gradient boosting fits trees sequentially, with each tree correcting the residual of the current ensemble. Stacked generalization (Wolpert, 1992) combines the predictions of several base learners with a meta-learner and can improve stability when the base models make different errors.

Clustering is widely used to segment operating conditions and equipment states. K-means (MacQueen, 1967) partitions observations into a fixed number of groups by minimising within-cluster variance. The number of clusters is often chosen with the elbow method or the silhouette score (Rousseeuw, 1987), and the resulting groups are interpreted through their feature profiles (Kaufman and Rousseeuw, 1990). In battery analytics, clustering can reveal usage regimes, aging stages or groups of packs that warrant the same maintenance action.

The present study differs from a single-task benchmark in that it applies exploratory analysis, regression, classification and clustering to the same UAV battery dataset. This makes the relationship between health estimation, state classification and unsupervised segmentation explicit. All models are implemented with the scikit-learn library (Pedregosa et al., 2011), which also makes the pipeline straightforward to reproduce.

# 3. Dataset

We use the public UAV Battery SOC and SOH Monitoring Dataset (Kaggle, 2026). It contains 15,000 records and 37 columns. Each record describes a battery observation with identifiers, chemistry, operation mode, flight phase, electrical measurements, thermal measurements, capacity and resistance indicators, and derived efficiency measures.

| Property | Value |
|---|---|
| Records | 15,000 |
| Columns | 37 |
| Missing values | 0 |
| Duplicate rows | 0 |
| Battery types | LiPo, Li-ion, LiHV |
| Flight phases | 7 |
| Operation modes | 3 |
| Targets | SOC (%), SOH (%) |
| State classes | 5 |
: Table 1: Dataset summary.

The two continuous targets are `soc_pct` and `soh_pct`. SOC ranges from 0 to 100%, while SOH ranges from 65.7 to 100%. A categorical column, `battery_state_category`, assigns each record to one of five states: `Low_SOC`, `Moderate_State`, `Healthy_High_SOC`, `Aging_State` and `Degraded`. The class distribution is strongly imbalanced. `Low_SOC` contains 10,361 records (69.1%), followed by `Healthy_High_SOC` (1,772), `Aging_State` (1,483), `Moderate_State` (1,337) and `Degraded` (47).

The dataset has no missing values and no duplicate rows, so imputation is not required. Battery chemistry is also imbalanced: LiPo accounts for 8,190 records, Li-ion for 4,560 and LiHV for 2,250. The seven flight phases are almost evenly represented, with between 2,095 and 2,190 records each.

Two properties of the data matter for interpretation. First, several variables are nearly deterministic functions of one another. The sum of SOC and depth of discharge is approximately 99.5 for the average record, and SOH is very strongly associated with cycle count and internal resistance. Second, the categorical classes are defined by clear SOC and SOH bands. These properties are consistent with a dataset that was generated from a battery model or assembled through a controlled simulation. We therefore treat the dataset as a realistic benchmark for methodology rather than as a sample of field failures. The limitations section discusses the consequences.

# 4. Methodology

## 4.1 Exploratory Analysis and Preprocessing

We first inspect the distributions of SOC and SOH, the correlation structure of the main electrical and aging variables, and the relationship between SOH and cycle count. These views guide feature selection and model interpretation.

All numeric features are standardised before modelling. For regression and classification we use an 80/20 train-test split with a fixed random seed. The classification split is stratified so that every class appears in both partitions. We exclude `soc_pct`, `soh_pct` and `depth_of_discharge_pct` from the model inputs because they are target variables or direct complements of a target. For SOH regression we additionally exclude `capacity_fade_pct` and `resistance_growth_pct`, which are direct degradation definitions, and retain 25 operating and aging signals. For classification we retain 27 features, including capacity fade and resistance growth, because the state label depends on both charge and health.

## 4.2 SOH Regression

The regression target is SOH in percent. We compare four models: linear regression, a random forest with 300 trees, gradient boosting with 300 trees and a learning rate of 0.05, and a stacking ensemble. The stacking ensemble uses a random forest and a gradient-boosting model as base learners, five-fold internal cross-validation, and a linear meta-learner. Models are evaluated on the held-out test set with root mean squared error (RMSE), mean absolute error (MAE) and the coefficient of determination (R²).

## 4.3 Battery-State Classification

The classification target is the five-class battery state. We compare logistic regression, a random forest with 300 trees, and gradient boosting with 300 trees and a learning rate of 0.05. Logistic regression and the random forest use balanced class weights to reduce the influence of the dominant `Low_SOC` class. We report accuracy and macro-F1. Macro-F1 gives every class equal weight and is therefore more informative than accuracy when one class contains most of the data. We also inspect the confusion matrix and per-class precision, recall and F1.

## 4.4 Health-State Clustering

For clustering we use six degradation features: cycle count, internal resistance, capacity fade, resistance growth, coulombic efficiency and energy efficiency. The features are standardised, and K-means is fitted for K = 2,...,8 with ten initialisations per value. We inspect the within-cluster inertia (elbow curve) and the silhouette score, then choose K and profile each cluster by its mean SOH, cycle count, internal resistance, capacity fade and SOC. A two-dimensional PCA projection is used only for visualisation and does not enter the clustering.

# 5. Results

## 5.1 Exploratory Findings

Figure 1 shows the two target distributions. SOC is strongly concentrated at low charge: more than half of the records have SOC equal to zero, and the remaining values spread towards 100%. SOH is much closer to a symmetric distribution, with a mean of 86.7% and a standard deviation of 7.9%. The contrast explains why SOC is difficult to predict as a continuous target but useful as a state label, while SOH is well suited to regression.

![Figure 1: Distributions of SOC and SOH. SOC has a large point mass at zero, whereas SOH is approximately symmetric.](images/fig1-dist.png)

Figure 2 plots SOH against cycle count. The relationship is strong and monotone decreasing, with a Pearson correlation of -0.96. Internal resistance has a correlation of -0.93 with SOH, and capacity fade and resistance growth are also closely related to health. These are the signals that the regression models exploit.

![Figure 2: SOH declines with cycle count. Colour encodes internal resistance.](images/fig3-soh-cycle.png)

## 5.2 SOH Regression

Table 2 reports the test-set results. The stacked ensemble is the best model, with R² = 0.9229, RMSE = 2.200 percentage points and MAE = 1.748 percentage points. The differences between models are small. Linear regression reaches R² = 0.9227, gradient boosting reaches 0.9227, and random forest reaches 0.9201. The stacking ensemble improves RMSE by only 0.003 percentage points over linear regression.

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| Linear regression | 2.203 | 1.749 | 0.9227 |
| Random forest | 2.239 | 1.776 | 0.9201 |
| Gradient boosting | 2.204 | 1.750 | 0.9227 |
| Stacking ensemble | 2.200 | 1.748 | 0.9229 |
: Table 2: SOH regression results on the test set. Errors are in percentage points of SOH.

![Figure 3: Predicted versus actual SOH for the stacked ensemble. The dashed line is the ideal y = x.](images/fig4-scatter.png)

Figure 3 shows that the predictions follow the diagonal closely across the full SOH range. The largest deviations occur at the low-SOH end, where the model has fewer examples. The feature-importance analysis in Appendix D ranks cycle count, internal resistance and capacity fade as the dominant predictors. The near-equivalence of linear and tree models is consistent with the monotone, almost linear relationship in Figure 2.

## 5.3 Battery-State Classification

Table 3 reports the overall classification results. Gradient boosting is clearly the strongest model, with 94.7% accuracy and a macro-F1 of 0.771. The random forest reaches 89.9% accuracy and 0.698 macro-F1, while logistic regression reaches 86.6% accuracy and 0.693 macro-F1. The gap between accuracy and macro-F1 reflects the class imbalance: the dominant `Low_SOC` class is easy to recognise, while the small `Degraded` class is much harder.

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Logistic regression | 0.866 | 0.693 |
| Random forest | 0.899 | 0.698 |
| Gradient boosting | 0.947 | 0.771 |
: Table 3: Battery-state classification results on the test set.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Aging_State | 0.865 | 0.902 | 0.883 |
| Degraded | 0.500 | 0.222 | 0.308 |
| Healthy_High_SOC | 0.912 | 0.904 | 0.908 |
| Low_SOC | 0.983 | 0.990 | 0.987 |
| Moderate_State | 0.802 | 0.743 | 0.771 |
: Table 4: Per-class results for the gradient-boosting classifier.

Table 4 and Figure 4 give the per-class view. `Low_SOC` is almost perfectly separated (F1 = 0.987), and `Healthy_High_SOC` and `Aging_State` also exceed 0.88 F1. `Moderate_State` is the most confused among the charge states, because its SOC range lies between the low and high groups. `Degraded` is the hardest class: only nine test records belong to it, the recall is 0.222, and most errors are assigned to `Aging_State`. This is an expected consequence of having 47 examples in the full dataset.

![Figure 4: Confusion matrix of the gradient-boosting classifier.](images/fig6-confusion.png)

## 5.4 Health-State Clustering

Figure 5 shows the elbow curve and silhouette score. The silhouette score is highest at K = 2 (0.547) and decreases for larger values of K. The elbow curve is also consistent with a small number of groups. We therefore use K = 2 for the final segmentation.

![Figure 5: Elbow curve and silhouette score for K = 2,...,8.](images/fig7-elbow.png)

Table 5 profiles the two groups. The healthy group contains 7,509 records with a mean SOH of 93.3%, about 251 cycles, an internal resistance of 29.8 mΩ and 6.3% capacity fade. The aging group contains 7,491 records with a mean SOH of 80.0%, about 749 cycles, an internal resistance of 50.5 mΩ and 18.9% capacity fade. Mean SOC is almost identical in the two groups (22.8% versus 22.5%), which shows that the clustering is driven by health rather than by charge level.

| Variable | Healthy | Aging |
|---|---:|---:|
| Records | 7,509 | 7,491 |
| Mean SOH (%) | 93.28 | 80.00 |
| Mean cycles | 251.5 | 748.6 |
| Mean resistance (mΩ) | 29.83 | 50.45 |
| Mean capacity fade (%) | 6.32 | 18.90 |
| Mean SOC (%) | 22.82 | 22.46 |
: Table 5: Cluster profiles for the K = 2 solution.

The PCA projection in Appendix D shows two separated regions, although the separation is less clear than the one-dimensional SOH gap because the projection discards information. The practical interpretation is still useful: the two groups correspond to maintenance-relevant health tiers, not to arbitrary subdivisions of the data.

# 6. Discussion

The most consistent finding is that SOH is highly predictable from operating and aging signals, and that the relationship is close to linear. Linear regression, gradient boosting and the stacked ensemble all land within 0.003 R² of one another. This does not make the ensemble useless, but it changes the interpretation: the ensemble is not discovering a complex nonlinear structure that simpler models miss. Instead, cycle count and internal resistance carry most of the information, and they enter the target almost additively.

The classification results show the same structure from a different angle. The dominant `Low_SOC` class is easy to recognise because its charge range is disjoint from the other states. The difficult cases are the adjacent charge states and the rare `Degraded` class. A single accuracy number hides this pattern, which is why macro-F1 and per-class metrics are necessary. For a deployment that cares about catching degraded packs, the current model would need cost-sensitive learning or additional examples of the rare class.

The label construction also deserves attention. The five states are not independent categories learned from raw telemetry; they are defined by SOC and SOH bands. This makes the classification task partly a discretisation problem. The high accuracy is therefore evidence that the model recovers the underlying bands, not evidence that it discovers an unknown fault taxonomy. A field deployment would need labels defined by maintenance outcomes rather than by thresholds.

The clustering result is simple but actionable. A two-group solution with a silhouette score of 0.55 separates healthy packs from aging packs, and the groups differ by roughly 13 percentage points of SOH and 500 cycles. Because the two groups have nearly identical mean SOC, the segmentation is not merely a relabelling of charge level. This is the property that makes it useful for maintenance planning: it groups packs by wear rather than by the current mission state.

Two dataset properties limit the strength of these conclusions. The first is regularity: several relationships are almost deterministic, and the class labels follow clear SOC and SOH bands. The second is balance by design: the flight phases are almost uniformly distributed, which is unusual for field telemetry. Both properties suggest that the data were generated or carefully curated rather than collected from uncontrolled flights. The methods are therefore demonstrated on a clean benchmark, and the numerical results should not be read as field-performance estimates.

# 7. Limitations and Future Work

The main limitation is external validity. The dataset appears to be generated from a battery model, and its near-deterministic relationships make SOH easier to predict than it would be in real flight data. A model trained on this data may overstate the accuracy that can be expected from voltage, current and temperature measurements alone.

The second limitation is the evaluation design. We use a single 80/20 split and moderate hyperparameter settings. A nested cross-validation study would give a more reliable estimate of generalisation and would make model selection less dependent on one test partition. The classification results are also sensitive to the 47 `Degraded` examples; a larger sample of that class is needed before drawing strong conclusions about fault detection.

The third limitation is scope. We model each record independently and do not use the temporal order of a flight. Remaining useful life (RUL), which is the natural next question for maintenance, requires sequence models or survival models over complete charge-discharge trajectories. We also do not model temperature-driven degradation explicitly, even though temperature is available.

Future work can proceed in three directions. First, the pipeline can be replicated on real UAV flight logs with timestamps and mission metadata. Second, RUL can be added as a sequence-to-one or sequence-to-sequence task using recurrent or transformer models. Third, the classification stage can use cost-sensitive losses and resampling to improve recall on `Degraded` packs, which are the most safety-relevant cases.

# 8. Conclusion

This paper presented a data mining study of UAV battery health and charge. On a public dataset of 15,000 records, SOH was predictable at R² = 0.923 with an RMSE of 2.20 percentage points. A gradient-boosted classifier reached 94.7% accuracy and 0.77 macro-F1 across five battery states. K-means clustering on degradation signals separated a healthy group (SOH ≈ 93%, about 251 cycles) from an aging group (SOH ≈ 80%, about 749 cycles) with a silhouette score of 0.55.

The results also carry a methodological lesson. When a linear model matches a stacked ensemble, the most important finding may be the simplicity of the underlying signal rather than the sophistication of the model. Reporting macro-F1 alongside accuracy, and profiling clusters instead of stopping at a label, gives a more complete picture of battery condition. The next step is to test whether these patterns survive on real flight data, where noise, temperature excursions and irregular usage will make the problem harder.

# References

Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5-32.

Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189-1232.

Kaufman, L. and Rousseeuw, P. J. (1990). *Finding Groups in Data: An Introduction to Cluster Analysis*. Wiley, New York.

MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. In *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability*, pages 281-297.

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., and Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.

Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53-65.

Wolpert, D. H. (1992). Stacked generalization. *Neural Networks*, 5(2), 241-259.

Kaggle (2026). UAV Battery SOC and SOH Monitoring Dataset. https://www.kaggle.com/datasets/colabsss/uav-battery-soc-and-soh-monitoring-dataset

# Appendix A. Reproducibility

All experiments use scikit-learn with a fixed random seed of 42. The regression and classification splits are 80/20. The classification split is stratified. The random forest uses 300 trees; gradient boosting uses 300 trees and a learning rate of 0.05. The stacking ensemble uses five-fold internal cross-validation and a linear meta-learner. K-means is fitted with ten initialisations for each value of K.

The dataset, analysis code, figures and presentation are available in the project repository:

https://github.com/yms300/uav-battery-health

# Appendix B. Variable Dictionary

The main variables are pack voltage and current, temperature, internal resistance, cycle count, SOC and SOH. Capacity fade and resistance growth describe aging, while coulombic and energy efficiency describe conversion losses. Flight phase, operation mode and battery chemistry provide categorical context. The state label combines charge and health bands.

# Appendix C. Model Configuration

Table 6 lists the main configuration choices. All models use the same standardised feature matrix and the same train-test split, so the comparison is controlled.

| Model and configuration |
|---|
| Linear regression — Ordinary least squares |
| Random forest — 300 trees, squared-error criterion |
| Gradient boosting — 300 trees, learning rate 0.05 |
| Stacking ensemble — Random forest + gradient boosting, five-fold CV, linear meta-learner |
| Logistic regression — Balanced class weights, maximum 1,000 iterations |
| Random forest classifier — 300 trees, balanced class weights |
| Gradient boosting classifier — 300 trees, learning rate 0.05 |
| K-means — K = 2,...,8, ten initialisations per K |
: Table 6: Model configuration and hyperparameters.

# Appendix D. Additional Figures

Figure 6 shows the correlation matrix of the main electrical, thermal and aging variables. Figure 7 reports the ten most important SOH predictors from the random forest. Figure 8 shows the PCA projection of the clustering features.

![Figure 6: Correlation matrix of key battery variables.](images/fig2-heatmap.png)

![Figure 7: Top SOH predictors by random-forest importance.](images/fig5-importance.png)

![Figure 8: PCA projection of the degradation features, coloured by K-means cluster.](images/fig8-pca.png)

# Appendix E. Evaluation Metrics and Interpretation

For regression, RMSE is the square root of the mean squared error and penalizes large deviations; it is expressed in percentage points of SOH. MAE is the mean absolute error and is less sensitive to outliers. R² is one minus the ratio of residual variance to total variance, so a value of 0.923 means the model explains 92.3% of the variation in the test set.

For classification, accuracy is the fraction of correctly predicted records. Macro-F1 averages the F1 score of each class with equal weight, so it reflects performance on rare classes. This matters here because Low_SOC contains most records and Degraded contains only 47. A model can have high accuracy while still missing most degraded packs.

For clustering, the silhouette score of a point is (b - a) / max(a, b), where a is the mean distance to points in its own cluster and b is the mean distance to the nearest other cluster. The mean silhouette ranges from -1 to 1; 0.55 indicates moderate but usable separation. The elbow curve provides a complementary view based on within-cluster inertia.

These metrics answer different questions. RMSE and MAE describe the size of prediction errors in percentage points. R² describes how much of the variation is captured. Accuracy and macro-F1 describe overall and class-balanced classification. Silhouette describes how well separated the discovered groups are. Reporting all of them prevents a single number from hiding a weakness.

In practice, a regression error of about 2 percentage points is small relative to the SOH range of 65-100%, so the model could support maintenance screening. The classification result is strong for the dominant charge states but weaker for Degraded, so a deployment should use a lower decision threshold or a cost-sensitive loss for that class. The two-cluster solution is best treated as a maintenance segmentation rather than a precise health diagnosis.
