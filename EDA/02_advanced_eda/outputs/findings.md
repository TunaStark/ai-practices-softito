# Telco Churn — EDA Findings

## Key findings

1. Overall churn rate is 26.5% — imbalanced, so accuracy is a misleading metric.
2. Contract type is the dominant driver: month-to-month churns at 42.7% vs two-year at 2.8%.
3. Tenure matters most in year one: 0-12 month customers churn at 47.4%.
4. Electronic-check payers churn at 45.3%, well above base — a friction/segment signal.
5. TotalCharges had 11 blank strings, all tenure=0 new customers (MAR) — filled with 0, not dropped.
6. Fibre-optic internet customers churn more than DSL/none — worth a service-quality probe.
7. No leakage detected: no categorical level predicts churn near-perfectly.

## What I'd tell the retention team

What I'd tell the retention team: churn is concentrated and therefore targetable. The highest-risk customer is a month-to-month, first-year, electronic-check, fibre-optic subscriber. Prioritise converting month-to-month customers to annual contracts (the single biggest lever), invest heavily in the first-year onboarding experience where churn peaks, investigate the electronic-check and fibre-optic pain points, and measure success with recall on churners — not overall accuracy.


## Driver lift table

```
         driver                     level  churn_rate  lift_over_base
  tenure_bucket                      0-12        47.4            20.9
  PaymentMethod          Electronic check        45.3            18.7
       Contract            Month-to-month        42.7            16.2
InternetService               Fiber optic        41.9            15.4
  tenure_bucket                     13-24        28.7             2.2
  tenure_bucket                     25-48        20.4            -6.1
  PaymentMethod              Mailed check        19.1            -7.4
InternetService                       DSL        19.0            -7.6
  PaymentMethod Bank transfer (automatic)        16.7            -9.8
  PaymentMethod   Credit card (automatic)        15.2           -11.3
  tenure_bucket                     49-60        14.4           -12.1
       Contract                  One year        11.3           -15.3
InternetService                        No         7.4           -19.1
  tenure_bucket                       61+         6.6           -19.9
       Contract                  Two year         2.8           -23.7
```