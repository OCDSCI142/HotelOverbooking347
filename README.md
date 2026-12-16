# Predicting Hotel Booking Cancellations

## Overview

Hotels lose money when they cannot anticipate cancellations: an empty room is lost revenue, and a resold room whose original guest shows up anyway means the hotel must "walk" that guest. This project predicts which bookings will cancel and then chooses the decision threshold that maximizes expected profit instead of defaulting to 0.5.

We compare logistic regression (plain, L1, L2, Elastic Net), a regression tree, Random Forest, AdaBoost, and XGBoost on the public [Hotel Booking Demand dataset](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) (119,390 bookings from a city hotel and a resort hotel in Portugal).

**Headline results**

- Best model: Random Forest, test AUROC 0.9551 (XGBoost is very close at 0.9530).
- Main drivers of cancellation: non-refundable deposit, lead time, and average daily rate.
- The profit-optimal threshold depends on what a walked guest costs, so the default of 0.5 is rarely best.

For the full write-up (methods, results, discussion, limitations), see the project documentation: **[Project_Documentation](./Project_Documentation.md)**.

## Repository Structure

```text
.
├── README.md
├── codes_and_results/
│   ├── PreprocessingAndBaselineModels.ipynb   # preprocessing, logistic regression, regression tree, deposit-type sensitivity
│   └── PreprocessingAndAdvancedModels.ipynb   # random forest, AdaBoost, XGBoost, profit and threshold analysis
└── data/
    └── hotel_bookings.csv                     # Kaggle Hotel Booking Demand dataset
```

## Requirements

- Python 3.12+
- numpy, pandas, scikit-learn, xgboost, matplotlib, jupyter

## Data

The raw file (119,390 rows, 32 columns) should be at `data/hotel_bookings.csv`.

## How to Run

**1. Clone the repository and install the packages**
  ```bash
  git clone https://github.com/OCDSCI142/HotelOverbooking347.git
  cd HotelOverbooking347
  pip install numpy pandas matplotlib scikit-learn xgboost jupyter
  ```
  **2. Copy the data to where the notebooks look for it**
  ```bash
  mkdir -p codes_and_results/data
  cp data/hotel_bookings.csv codes_and_results/data/
  cp data/hotel_bookings.csv codes_and_results/
  ```
  **3. Run the notebooks**
  ```bash
  jupyter notebook codes_and_results
  ```
  Open a notebook and choose **Run All**. The two notebooks are independent:
  - `PreprocessingAndBaselineModels.ipynb`: preprocessing, logistic regression,
  and regression tree
  - `PreprocessingAndAdvancedModels.ipynb`: preprocessing (no nested CV), Random Forest, AdaBoost, XGBoost, and the      profit analysis

## Models

| Model | Description |
| --- | --- |
| Logistic regression (plain, L1, L2, Elastic Net) | Interpretable linear baseline |
| Regression tree | Single pruned tree, captures non-linearities and interactions |
| Random Forest | Many decorrelated trees, averaged |
| AdaBoost | Sequential trees that reweight hard observations |
| XGBoost | Optimized gradient boosting |

## License

This project was done for educational purposes. Feel free to use with attribution.
