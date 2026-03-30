# Predicting Customer Attrition on the Google Merchandise Store

An applied machine learning project that uses website behavioral data from the Google Merchandise Store to predict whether a customer will return by year-end. Built with an LSTM architecture that processes sequential user activity over monthly time steps, achieving an AUC of 0.94 and recall of 93.7% on held-out test data.

## Authors

Diego Moss, Sammy Cayo, Conor Huh, Roz Huang, Jasmine Lau

## Motivation

Retaining existing customers is significantly more cost-effective than acquiring new ones. This model enables an organization to run monthly predictions on user return behavior, identifying at-risk customers who may benefit from targeted retention strategies such as promotions, rewards programs, or personalized outreach.

## Dataset

The data comes from the [Google Analytics Sample dataset](https://www.kaggle.com/datasets/bigquery/google-analytics-sample) hosted on BigQuery. It contains 714,584 unique visitor sessions across 13 months of activity on the Google Merchandise Store.

**Features (27 total):**

*Numeric (15)* — visitNumber, total_hits, total_pageviews, total_screenviews, total_sessionQualityDim, total_timeOnSite, total_totalTransactionRevenue, total_transactions, num_product_list_views, num_product_detail_views, num_ATC, num_RFC, num_Checkout, num_Purchase, num_Refund

*Categorical (12, label-encoded)* — trafficSource_source, socialEngagementType, channelGrouping, device_browser, device_operatingSystem, device_deviceCategory, geoNetwork_continent, geoNetwork_subContinent, geoNetwork_country, geoNetwork_region, geoNetwork_metro, geoNetwork_city

**Target:** Binary label indicating whether the user visits the site again in any subsequent month.

## Approach

### Data Engineering

Raw session-level data from BigQuery was aggregated per user per month into a 3D tensor of shape `(users, features, months)`. E-commerce action types from the hits table (product views, add-to-cart, checkout, purchase, refund) were aggregated and merged with the session-level features.

A set of "stable" features was also created by averaging each user's dynamic features across all time steps, capturing their overall behavioral profile.

### Sequence Construction

To prevent data leakage from future time steps, user data was restructured into incrementally growing sequences — the first sample contains only month 1, the second contains months 1–2, the third months 1–3, and so on. Sequences were zero-padded to a uniform length of 13 and masked during training.

### Class Balancing

The sequencing step expanded the dataset to ~10 million samples. To make training tractable, negative cases were randomly downsampled to match the number of positive cases while preserving all positive examples. Stratified splitting ensured consistent class ratios across the 60/20/20 train/validation/test split.

### Model Architecture

**Baseline — Logistic Regression (Keras Dense layer):**
Trained on stable features only. Achieved 79.7% test accuracy, 84.3% precision, and 73.1% recall after 5 epochs.

**Primary — LSTM with Dual Input Streams:**

| Component | Detail |
|---|---|
| Dynamic input | Sequential features → Masking layer → LSTM (50 units) |
| Stable input | Averaged features → Dense layer |
| Merge | Concatenation of LSTM output + stable dense output |
| Output | Dense (sigmoid) for binary classification |
| Regularization | Dropout (0.2), additional Dense layer (50 units) |
| Optimizer | Adam (lr=0.001) |
| Training | 10 epochs, batch size 32 |

### Hyperparameter Tuning

A grid search was conducted over dropout rate (0.2, 0.5), additional dense layer size (None, 50), epochs (10, 15), and learning rate (0.001, 0.0001). The best configuration used dropout=0.2, an additional 50-unit dense layer, 10 epochs, and lr=0.001.

## Results

| Model | Accuracy | Precision | Recall | AUC |
|---|---|---|---|---|
| Baseline (Logistic Regression) | 79.7% | 84.3% | 73.1% | ~0.90 |
| **LSTM (Best)** | **86.0%** | **81.2%** | **93.7%** | **0.94** |

The LSTM model substantially outperforms the baseline, particularly in recall — correctly identifying 93.7% of returning customers — making it well-suited for retention-focused use cases where missing a returnable customer is costly.

## Tech Stack

- **Language:** Python 3.11
- **Deep Learning:** TensorFlow / Keras
- **Data Processing:** NumPy, Pandas, scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **Data Source:** Google BigQuery
- **Environment:** Google Colab (GPU)

## Repository Structure

```
├── Predicting_Attrition_of_an_Online_Store_Site.ipynb   # Full pipeline notebook
├── README.md
├── *.npy                          # Saved feature arrays and splits
└── *.keras                        # Saved model checkpoints
```

## Future Work

- Richer feature engineering (e.g., session quality scores, visit recency/frequency/monetary features)
- More granular time resolution (weekly or daily instead of monthly)
- Broader hyperparameter search space
- ML fairness auditing and bias mitigation
- Deployment as a scheduled prediction pipeline for monthly organizational use
