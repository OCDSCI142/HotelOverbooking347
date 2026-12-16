# Solving Hotel Overbooking with Machine Learning

## Introduction

Within the hospitality industry, an unsold hotel room represents a permanent loss in revenue that is difficult to make up for in subsequent days. Cancelled rooms can additionally cause revenue losses by complicating occupancy predictions, disrupting staff/supply schedules, and forcing hotels into offering last-minute discounts. In order to head-off these financial and operational challenges, our goal is to use machine learning to identify reservations that are most likely to be cancelled so that hotels may take proactive measures. To do this, we will be using historical booking records from the Kaggle *Hotel Booking Demand* dataset (originally compiled by Antonio, de Almeida, and Nunes).

This problem is particularly interesting because it combines human behavioral patterns, seasonal factors, and business management rather than just one type of predictor. This model can also be used as a foundational piece for management of the entire hotel. For example, it can be used to allow for overbooking without risking revenue loss through guest relocation, or it can be used to optimize the allocation of staff and resources within a specific time period.

Our approach treats cancellation prediction as a binary classification problem, and it consists of a four-stage machine learning pipeline:

1.  **Preprocessing:** Handling missing values through interpolation and K-Nearest Neighbors (KNN) imputation, applying square-root and log transformations to reduce skewness in continuous variables (such as lead time and average daily rate), recoding numerically encoded Boolean and categorical variables into meaningful labels, and applying Z-score or min-max standardization.

2. **Feature Selection:** Filtering out variables that show weak correlation with the target outcome (`is_canceled`) or those that are potentially leaky and applying Elastic Net regularization within logistic regression to perform embedded feature selection and control multicollinearity.

3. **Model Selection & Tuning:** Evaluating a diverse set of classification algorithms - Logistic Regression, Random Forest, XGBoost/AdaBoost, and Support Vector Machines (using 5-fold cross-validation on an 80% training split for both algorithm comparison and hyperparameter tuning).

4.  **Evaluation Protocol:** Assessing the final selected model on a held-out 20% test set across AUROC, accuracy, precision, recall, and F1-score.

## Setup

Dataset: Hotel Booking Demand (Kaggle) contains booking records for one city hotel and one resort hotel in Portugal.

| Statistic | **Value** |
|----|----|
| Bookings | 119,390 |
| Original columns | 32 (31 raw predictors plus target) |
| Cancellation rate (`is_canceled`) | 37.0% canceled, 63.0% not canceled |
| Hotel type | 66.4% city hotel, 33.6% resort hotel |
| After cleaning | 95,365 train / 23,845 test rows (stratified 80/20 split) |
| Encoded features | 59 (12 numerical features standardized) |
| Duplicate rows (raw) | 31,994 exact duplicates (26.8%); kept, since there is no booking ID |
| Test rows identical to a training row | 7,582 of 23,878 (31.8%), before zero-guest rows were removed |

Lead time is informative; non-canceled bookings are heavily concentrated at very short lead times, while canceled bookings have a much longer tail, out to roughly 600 days. Deposit type is similarly informative:

| Deposit type | **Cancellation rate** | **Bookings**     |
|------------------|-----------------------|------------------|
| No deposit       | 28.38%                | 29,694 / 104,641 |
| Non-refundable   | 99.36%                | 14,494 / 14,587  |
| Refundable       | 22.22%                | 36 / 162         |

Our experimental setup featured two main parts:

### Preprocessing

- Identify 13 categorical variables; stratified 80/20 train/test split (seed 347). Drop 6 predictors: reservation_status, reservation_status_date, and assigned_room_type (hindsight variables known only after the outcome); required_car_parking_spaces (non-zero only for non-canceled bookings, so also known after the outcome); and arrival_date_week_number and arrival_date_day_of_month (judged uninformative, but a next step for analysis to implement surge pricing).

- Group high-cardinality features: country, from 168 groups into 3 groups (Portugal, other Europe, non-Europe); agent, from 317 groups into 5 groups (top 3 agents from the training data, other agents, no agent); company, from 332 groups into 2 (company vs no company).

- Remove 180 zero-guest bookings (147 train, 33 test); set missing children entries to 0; recode meal Undefined as SC (self-catering, rather than bed and breakfast); replace Undefined market segment with the mode and Undefined distribution channel with the most common channel within its segment; impute 478 missing country values (372 train, 106 test) with KNN (k = 5).

- One-hot encode categoricals (drop first level); standardize 12 numerical features.

- Grouping, imputation, and encoding are fit on the initial training split. Numerical scaling is re-fit within each CV fold.

### Evaluation protocol

- Baselines (logistic regression and regression tree): nested CV, 5 outer folds for performance and 5 inner folds for hyperparameter selection by AUROC. Reported as mean ± SD across outer folds. Standardization sits inside the pipeline, so it is re-fit on each training fold. The tree's predicted probability is the leaf mean, with class labels assigned at 0.5.

- Ensembles (Random Forest, AdaBoost, XGBoost): tuned with 5-fold stratified CV on AUROC (full grid for Random Forest and AdaBoost; 20 random draws from a 96-combination grid for XGBoost), then scored once on the held-out test set (23,845 bookings).

- Threshold selection: out-of-fold probabilities from 5-fold CV on the training data, maximizing profit over 95 candidate thresholds (0.05 to 0.99).

**Computing environment:** Jupyter notebook run (ipykernel), with `n_jobs = -1`

For our problem setup, we had two main tasks: binary classification and profit forecasting. The first problem, binary classification, follows this framework: Given booking features X, estimate P(cancel) and predict a cancellation when that probability exceeds a threshold t. The profit forecasting uses these predicted cancellations to determine whether or not hotels will resell rooms/overbook:

- True positive (guest cancels, room resold): gain equal to the booking's room revenue (ADR × nights) plus a small expected parking add-on (average parking spaces × €15). Training-set average about €359.

- False positive (guest shows up, hotel has resold): the hotel pays a walk cost made of the guest's stay elsewhere (ADR × nights), one free night as goodwill (1 × ADR), and a €15 taxi. Training-set average about €475.

Profits are measured relative to not overbooking at all, so a predicted non-cancellation changes nothing. Hotels will overbook when p × revenue &gt; (1 − p) × walk cost. With the averages above, that is p &gt; 0.57; the notebook applies the rule per booking using each booking's own numbers. Because this rule relies on well-calibrated probabilities, we also pick the threshold by cross-validated profit. A "perfect information" benchmark (reselling exactly/only the rooms that cancel) gives an upper bound on profit.

## Results

### Baseline models (nested 5×5 CV, mean ± SD)

| Model | **AUROC** | **Avg. precision** | **Accuracy** | **F1** |
|----|----|----|----|----|
| Plain logistic | 0.8878 ± 0.0025 | 0.8475 ± 0.0034 | 0.8098 ± 0.0020 | 0.7164 ± 0.0037 |
| L1 logistic | 0.8877 ± 0.0025 | 0.8475 ± 0.0034 | 0.8098 ± 0.0020 | 0.7163 ± 0.0038 |
| L2 logistic | 0.8878 ± 0.0025 | 0.8475 ± 0.0034 | 0.8098 ± 0.0018 | 0.7163 ± 0.0035 |
| Elastic Net | 0.8878 ± 0.0025 | 0.8475 ± 0.0034 | 0.8099 ± 0.0020 | 0.7163 ± 0.0038 |
| Regression tree | 0.9264 ± 0.0018 | 0.8960 ± 0.0030 | 0.8480 ± 0.0014 | 0.7870 ± 0.0023 |

Plain and regularized logistic regression perform essentially identically, so regularization adds nothing measurable here. The regression tree beats them by about 0.039 AUROC.

### Ensemble models (held-out test set)

| Metric             | **Random Forest** | **AdaBoost** | **XGBoost** |
|------------------------|-------------------|--------------|-------------|
| CV AUROC (tuning)      | 0.9506            | 0.9226       | 0.9489      |
| Train AUROC            | 0.9996            | 0.9257       | 0.9897      |
| Test AUROC             | 0.9551            | 0.9262       | 0.9530      |
| Test average precision | 0.9366            | 0.8957       | 0.9329      |
| Accuracy               | 0.8863            | 0.8515       | 0.8831      |
| Precision              | 0.8702            | 0.8450       | 0.8614      |
| Recall                 | 0.8147            | 0.7341       | 0.8159      |
| F1                     | 0.8415            | 0.7857       | 0.8380      |

Random Forest does best, but XGBoost is very close. XGBoost test confusion matrix: 13,847 true negatives, 1,160 false positives, 1,627 false negatives, 7,211 true positives.

### Most important features

| Model | **Top 3 features** |
|----|----|
| Logistic regression (largest coefficients) | Non-refundable deposit, previous cancellations, agent 240 |
| Regression tree | Non-refundable deposit (importance 0.394), other agent (0.118), lead time (0.091) |
| Random Forest | Lead time, non-refundable deposit, ADR |
| AdaBoost | Non-refundable deposit, lead time, previous cancellations |
| XGBoost | Non-refundable deposit, lead time, ADR |

### From probability to profit (test set)

| Model | **Rule** | **Rooms resold (TP)** | **Guests walked (FP)** | **Profit (€)** | **% of perfect** |
|----|----|----|----|----|----|
| – | Perfect information | 8,838 | 0 | 3,374,351 | 100.0 |
| Random Forest | Per-booking rule | 6,832 | 774 | 2,091,122 | 62.0 |
| Random Forest | CV threshold t = 0.54 | 7,056 | 939 | 2,087,661 | 61.9 |
| Random Forest | Default t = 0.50 | 7,211 | 1,085 | 2,082,118 | 61.7 |
| XGBoost | Default t = 0.50 | 7,211 | 1,160 | 2,055,648 | 60.9 |
| XGBoost | Per-booking rule | 6,803 | 849 | 2,053,704 | 60.9 |
| XGBoost | CV threshold t = 0.58 | 6,845 | 870 | 2,051,132 | 60.8 |
| AdaBoost | t = 0.50 (also the CV choice) | 6,488 | 1,190 | 1,740,129 | 51.6 |
| AdaBoost | Per-booking rule | 3,643 | 46 | 1,168,994 | 34.6 |

For Random Forest, profit is nearly identical across the three rules (about €2.08M to €2.09M), but t = 0.54 walks about 13% fewer guests than t = 0.50 (939 vs 1,085) and earns about €5.5k more. For XGBoost the CV threshold (0.58) walks about 25% fewer guests (870 vs 1,160) at about €4.5k less profit. Walked guests carry intangible costs (reputation, loyalty) that the euro estimate does not fully capture. AdaBoost clearly performs the worst; its predicted probabilities cluster around 0.5, so the threshold barely changes anything and the per-booking rule resells far too few rooms.

### Supplementary Results and Parameter Choices

**Regularization:** Across folds the CV most often picked C = 10 for all three penalties, i.e. weak regularization, and an Elastic Net L1 ratio of 0.75 in every fold. L1, L2, and Elastic Net produced very similar coefficients and nearly identical scores.

**Regression Tree:** Min samples per leaf = 50 and a very small pruning α (0.00001) were selected in all five folds, so the tree is only lightly pruned. Max depth was 20 in three folds and unrestricted in two.

**Random Forest:** 8 grid settings gave CV AUROC between 0.944 and 0.951. max_features = 0.25 (14 of 59) with min_samples_leaf = 1 was best, while plain bagging (max_features = 1.0) landed in the bottom half, consistent with trees all splitting on the same few strong features when every feature is available. Out-of-bag error falls from 0.1246 at 25 trees to 0.1165 at 100, then flattens (0.1157 at 300, 0.1150 at 500), so 300 trees is enough.

**AdaBoost:** the best setting (depth 3, learning rate 1.0, 300 rounds, CV AUROC 0.9226) sits at the edge of the grid on all three axes, so a wider search (deeper trees, more rounds) might improve it. Test misclassification error drops quickly in the first 50 rounds and is flat after about 170, with training and test error tracking closely.

**XGBoost:** best of 20 random draws (CV AUROC 0.9489): depth 8, learning rate 0.1, 600 rounds, subsample 0.8, all columns. Test log-loss flattens near 0.26 while training log-loss keeps falling (train AUROC 0.9897 vs test 0.9530). The curve suggests early stopping could use fewer trees, but we kept the CV-chosen 600 because that curve is drawn on the test set and must not drive model selection. Importances use total gain: with XGBoost's default (average gain), non-refundable deposit would take about 80% of the importance because it is used only about 90 times, mostly near the root, each time with a large gain.

## Discussion

The Random Forest test AUROC of 0.955 is the strongest result in our comparison, with XGBoost essentially tied at 0.953. The gap between them is about the size of the cross-validation standard deviation (roughly 0.002), so we would not call a decisive winner. AdaBoost loses more significantly at 0.926, and its recall of 0.734 means it misses more cancellations. The tuned AdaBoost settings also sit at the edge of our search grid, so a wider search might narrow that gap, which we did not test.

The jump from regularized logistic regression (0.888) to a single regression tree (0.926) indicates substantial non-linear structure and interactions in the data. For example, the meaning of a long lead time likely depends on deposit type, customer type, and booking channel. Plain and regularized logistic regression scored identically, so regularization added nothing measurable here. Ensembles added a further 0.03 AUROC over the single tree, mostly by reducing variance. All the models agree on the main drivers of cancellation: non-refundable deposit, lead time, and ADR.

The most important consideration when looking at these results is data leakage and duplication. Non-refundable bookings cancel 99.4% of the time, which seems counterintuitive to human logic and may reflect how the label was recorded rather than an actual reflection of reality. Removing deposit type cost the logistic models about 0.010 AUROC but cost the regression tree only 0.0009, which suggests other features carry much of the same signal. We ran this check only on the baseline models, not the ensembles.

The profit analysis shows that the best decision threshold depends on what a walked guest costs. At our base estimate, the CV-chosen threshold for the Random Forest (0.54) earns about the same as the default 0.50 (about €2.09M vs €2.08M, roughly 62% of the perfect-information benchmark) but walks about 13% fewer guests. If walking a guest costs three times more, the best threshold rises to 0.79, and profit nearly doubles relative to 0.50 (€1.53M vs €0.82M), though these profit estimates rely on assumptions specific to these hotels and will vary between different hotels.

With more time and a more expansive dataset, richer features such as local events, seasonality, and competitor pricing could capture demand shocks that booking records alone cannot, and a cost-sensitive loss function could build the walk-versus-empty-room tradeoff into training instead of applying it afterward.

## Conclusion

We predicted hotel booking cancellations on 119,390 bookings from two Portuguese hotels, comparing regularized logistic regression, a pruned regression tree, Random Forest, AdaBoost, and XGBoost. Tree-based ensembles clearly outperformed linear models, with Random Forest the best (test AUROC 0.9551) and XGBoost close behind. Deposit type is the strongest predictor but may leak future information, and removing it hurts the logistic models more than the tree. Finally, we showed that the best decision threshold depends on the cost of walking a guest: the default 0.5 is rarely optimal, and a CV-chosen threshold reduces walked guests by about 13% (Random Forest) at essentially the same profit.

## References

Herrera, A., Arroyo, Á., Jiménez, A., & Herrero, Á. (2024). *Forecasting hotel cancellations through machine learning*. *Expert Systems*, 41(9), e13608. https://doi.org/10.1111/exsy.13608

Kaggle, Hotel Booking Demand dataset: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
