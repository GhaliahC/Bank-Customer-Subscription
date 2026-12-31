# Bank Customer Subscription

Predicting whether a bank customer subscribes to a term deposit (`y`: `yes=1`, `no=0`) using the Bank Marketing dataset (45,211 records, 17 attributes).

## Models & Setup
- **Logistic Regression:** `max_iter=5000`, `class_weight="balanced"`
- **Decision Tree:** `class_weight="balanced"`, `max_depth=8`, `min_samples_leaf=10`, `min_samples_split=20`
- **Random Forest:** `n_estimators=500`, `n_jobs=-1`, `class_weight="balanced_subsample"`, `max_depth=10`, `min_samples_leaf=5`, `min_samples_split=10`

## Results
| Model | Accuracy | Precision (Class 1) | Recall (Class 1) | F1-score (Class 1) |
| --- | --- | --- | --- | --- |
| Logistic Regression | 84.56% | 0.42 | 0.81 | 0.55 |
| Decision Tree | 80.64% | 0.36 | 0.87 | 0.51 |
| Random Forest | 84.16% | 0.42 | 0.86 | 0.56 |

## Key Correlation Findings
- Highest positive correlation with `y`: `duration` (`0.3945`)
- Lowest negative correlation with `y`: `campaign` (`-0.0732`)

## Conclusion
Random Forest achieved the best overall minority-class performance (`F1 = 0.56`).
