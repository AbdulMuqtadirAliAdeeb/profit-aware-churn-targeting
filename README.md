# Who Should Get a Retention Offer?

**Profit-aware customer churn targeting on the IBM Telco dataset**

Most churn projects stop at predicting who will leave. This one goes a step further and asks which customers are worth contacting, given what an offer costs and what each customer is worth. It also explains the predictions with SHAP and checks how evenly the model treats customer groups.

**Result:** under the assumptions below, contacting only customers with a positive expected gain earns about **$10,600 per 1,000 customers**. That is 19% more than using the usual best-F1 threshold, with fewer customers contacted (31% against 38%). Offering the deal to everyone would lose about $14,800.

![Campaign profit by targeting policy](outputs/profit/policy_comparison.png)

## Targeting by profit

A customer is contacted when

```
P(churn) x acceptance rate x monthly charge x months retained x margin  >  offer cost
```

The dataset has no campaign data, so these values are **assumptions, not measurements**:

| Assumption | Value |
|---|---|
| Cost per customer contacted | $50 |
| Contacted churners who accept and stay | 30% |
| Months a saved customer stays | 12 |
| Profit margin on monthly charges | 50% |

| Policy | Contacted | Churners reached | Profit per 1,000 customers (95% interval) |
|---|---|---|---|
| Contact everyone | 100% | 100% | -$14,838 (-$18,018 to -$11,287) |
| All month-to-month customers | 56% | 87% | $1,903 (-$707 to $4,664) |
| Model, best-F1 threshold | 38% | 77% | $8,896 ($6,546 to $11,299) |
| Model, best-profit threshold | 33% | 71% | $9,742 ($7,449 to $12,092) |
| **Model, per-customer value** | 31% | 65% | **$10,580 ($8,234 to $13,021)** |

- **Against the F1 threshold**, the per-customer policy earns $1,684 more per 1,000 customers (95% interval $858 to $2,523).
- **Against a single profit-tuned threshold**, the gain is $839, but the interval (-$37 to $1,775) includes zero, so that advantage is not certain.
- **The probabilities are reliable enough to use:** predicted and actual churn rates differ by 2.4 percentage points on average across ten risk groups.
- **The assumptions matter most:** if saved customers stay only 6 months, profit falls from $10,580 to about $440.

![Profit under different assumptions](outputs/profit/sensitivity.png)

## Two outreach lists

Some customers are at risk but not worth the main team's time at $50 each. They go on a second list, which new staff can use to practise retention calls.

The dataset does not record who accepted an offer, so acceptance cannot be predicted. Customers are split by the acceptance rate their offer would need to break even.

| List | Needed acceptance | Customers | Share of all churners | Profit per $50 contact |
|---|---|---|---|---|
| Main team | under 30% | 31% | 65% | +$35 |
| Training list | 30% to 60% | 17% | 17% | -$19 |
| No contact | over 60% | 53% | 18% | -$42 |

The training list only pays for itself if contacts are cheap: up to about $15 each if 15% accept. Anything above that is a training cost.

**Is it fair?** An offer is a benefit, so contacting more seniors does not harm them. The fairer question is who leaves without being offered anything. That is 23% of non-senior churners, against 4% of senior churners. If the scores were used for something harmful, such as raising prices, this reasoning would no longer hold.

![Which list churners end up on](outputs/outreach/churners_by_group.png)

## Other findings

- **Who leaves:** 43% of month-to-month customers churn, against 3% on two-year contracts. First-year, fibre-optic and electronic-check customers are also high risk.
- **Model choice matters little here:** six models land between 0.835 and 0.840 test AUC, with overlapping 95% intervals. Logistic regression is almost as good as boosting.
- **Fairness:** results are nearly identical for men and women, but not by age. With profit targeting, 43% of loyal seniors would be contacted, against 14% of loyal non-seniors.

![Churn rate by customer segment](outputs/eda/churn_rate_by_segment.png)

## Model comparison

Test set: 1,407 customers, not used for tuning, model selection or threshold choice.

| Model | CV AUC | Test AUC (95% interval) | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **CatBoost (selected)** | 0.850 | 0.840 (0.819–0.861) | 0.54 | 0.77 | 0.63 |
| XGBoost | 0.850 | 0.840 (0.818–0.861) | 0.53 | 0.75 | 0.62 |
| LightGBM | 0.849 | 0.840 (0.818–0.861) | 0.53 | 0.77 | 0.62 |
| Random Forest | 0.848 | 0.837 (0.815–0.858) | 0.54 | 0.75 | 0.63 |
| Logistic Regression | 0.846 | 0.835 (0.812–0.857) | 0.53 | 0.74 | 0.62 |
| Neural Network (Keras MLP) | 0.844 | 0.837 (0.815–0.858) | 0.56 | 0.68 | 0.61 |

Precision, recall and F1 are for the churn class, at each model's own tuned threshold.

![SHAP summary](outputs/explainability/shap_summary.png)

## Method

1. **Clean:** drop 11 never-billed customers, leaving 7,032, and add a tenure band.
2. **Split:** stratified 80/20 split.
3. **Tune:** randomised search with 5-fold cross-validation on the training set. Scaling and encoding sit inside each pipeline to prevent leakage. The neural network uses a fixed architecture with early stopping.
4. **Select:** the best cross-validated AUC picks the model, and out-of-fold predictions set its threshold.
5. **Evaluate:** score the test set, then run SHAP and AIF360 fairness metrics on the selected model.
6. **Target:** check calibration, then compare contact policies by profit. Both profit and F1 thresholds are set on training data only.
7. **Assign:** split customers into a main list, a training list and no contact.

## Run it

Tested with Python 3.13 on Windows. The full run takes about 5 to 10 minutes.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python run_pipeline.py          # regenerates everything in outputs/ and models/
python -m pytest                # runs the tests
```

Or open [main.ipynb](main.ipynb) for the same analysis step by step.

## Project structure

```
main.ipynb         Step-by-step analysis with results
run_pipeline.py    Runs the full project
src/
  config.py        Paths and constants
  data.py          Cleaning, splitting, preprocessing
  models.py        Six models and their search spaces
  evaluate.py      Training, selection, threshold, metrics
  explain.py       SHAP
  fairness.py      Group rates and AIF360 metrics
  profit.py        Contact policies, campaign profit, sensitivity
  outreach.py      Main and training lists, missed churners by group
  plots.py         Chart style and exploratory charts
tests/             Checks for leakage, thresholds, fairness groups, profit and lists
data/raw/          Source dataset
outputs/           Charts and result tables
```

## Limitations

- The data is a single snapshot of a fictional company, so performance on real or future customers is untested.
- SHAP shows what the model relies on, not what causes churn.
- The dollar figures rest on assumed costs, acceptance and margins. A pilot campaign with a control group would be needed to measure them.
- Acceptance is assumed to be the same for every customer, and an offer is assumed never to prompt a loyal customer to leave.
- The gap between seniors and others is measured and discussed, not corrected.

## Credits

This project grew out of a master's group project on churn prediction, which produced the first versions of the models, SHAP analysis and fairness check. The rebuilt pipeline, the profit analysis and the outreach lists are my own extension.

The data is IBM's sample [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).
