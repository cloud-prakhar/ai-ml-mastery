# B1 — House-Price Prediction

**Tier:** 🟢 Beginner &nbsp;|&nbsp; **Effort:** Short module

> ⚠️ **Teaching example, not a valuation tool.** The data is synthetic: prices come from a published
> formula plus random noise. There is no real market, no location beyond one distance, and no change
> over time. Never use this model to price a real home.

---

## 1. Problem statement

An estate agent wants a quick first estimate of a home's price from four facts: its floor area,
bedrooms, age and distance from the centre. The estimate must be better than quoting the average
price. The tool must also **say when it cannot help**, rather than guess about a home unlike any it
has seen.

## 🎯 2. Learning objectives

By completing this project you will be able to:

- Build up from a simple baseline, and show that each extra step earns its place
- Choose a model using **only the training rows**, then use the test rows **once**
- Explain an error measure in plain words, and say when it would mislead
- Save a model without `pickle`, and check the file when you load it
- Refuse input the model cannot support

This project applies ideas that the modules teach. For the mechanisms, see
[Your First scikit-learn Model](../../../01-python-foundations/14-your-first-scikit-learn-model.md),
[Regression](../../../05-machine-learning/03-regression.md),
[Cross-Validation](../../../07-model-evaluation/01-cross-validation-and-comparing-models.md) and
[Regression Metrics](../../../07-model-evaluation/05-regression-metrics.md).

## 3. Architecture

**🏠 Analogy.** Think of a student who practises on past papers, picks the study method that works
best, and then sits one real exam. If they had seen the exam first, a high mark would prove nothing.
The training rows are the past papers, and the test rows are the exam.

```mermaid
flowchart TD
    A[housing.csv] --> B[Check the data]
    B --> C{Split}
    C -->|120 rows| D[Compare 4 models with cross-validation]
    C -->|30 rows, locked away| G[Test once]
    D --> E[Choose the lowest error]
    E --> F[Fit on all 120 training rows]
    F --> G
    G --> H[Save as JSON]
    H --> I[Predict, or refuse]
```

**Component decisions:**

| Component | Choice | Why | What we rejected and why |
| --- | --- | --- | --- |
| Model | Linear regression | Lowest cross-validated error, and easy to explain | Random forest: about twice the error here |
| Comparison | 5-fold cross-validation on the training rows | Uses every training row, and leaves the test rows untouched | Comparing on the test rows: the winner's score would look too good |
| Error measure | Root mean squared error (RMSE) | In the same units as price, and large misses count more | R² alone: it does not say how far off a price is |
| Saved model | JSON (JavaScript Object Notation) | Readable text that cannot run code when loaded | `pickle`: loading a file can run any code hidden in it |
| Unusual homes | Refuse them | The model has no evidence outside its training range | Guessing: the answer would look just as confident |

## 4. Prerequisites

**Modules:** [01 Python Foundations](../../../01-python-foundations/README.md),
[05 Machine Learning](../../../05-machine-learning/README.md),
[07 Model Evaluation](../../../07-model-evaluation/README.md)

**Tools:** Python 3.14 or newer. Docker is optional.

**Accounts/keys:** none.

**Hardware:** any laptop. No graphics card is needed.

## 5. Dataset

| Field | Value |
| --- | --- |
| Source | [`housing.csv`](../../../datasets/samples/README.md), made by this repository |
| Licence | The [repository licence](../../../LICENSE) |
| Size | Under 5 KB |
| Rows | 150: 120 for training and 30 for testing |
| Obtained by | Already in the repository, so there is nothing to download |

**The data is synthetic and contains no personal data.** Its formula is public:

```
price = 60 + 3.2 × area + 12 × bedrooms − 1.4 × age − 4.5 × distance + noise
```

The noise has a standard deviation of 18. No model can predict that part, so **an RMSE of about 18 is
roughly the best you can expect on new data**. Real projects almost never know this limit.

## 6. Setup

From the root of your clone:

```bash
cd projects/beginner/house-price-prediction

python3.15 -m venv .venv           # Windows: py -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

If you installed Python 3.14, use `python3.14` instead. Run every command below from this folder.

## 7. Source code

| File | What it does |
| --- | --- |
| [`house_prices/data.py`](house_prices/data.py) | Loads, checks and splits the data |
| [`house_prices/model.py`](house_prices/model.py) | Compares models; predicts; saves and loads the chosen one |
| [`house_prices/train.py`](house_prices/train.py) | Training command |
| [`house_prices/predict.py`](house_prices/predict.py) | Prediction command |
| [`tests/test_house_prices.py`](tests/test_house_prices.py) | Tests |
| [`requirements.txt`](requirements.txt) | Pinned dependencies |
| [`Dockerfile`](Dockerfile) | Optional container |

The code folder is called `house_prices`, not `src`. Every project needs its own name, because the
repository's tests run together and two packages called `src` would clash.

## 8. Step-by-step explanation

### Step 1 — Check the data before trusting it

`load_housing` stops if a column is missing, a number is missing or impossible, or a property appears
twice. A repeated property matters most: one copy could land in the training rows and the other in
the test rows. The model would then be tested on a home it had already seen.

### Step 2 — Lock the test rows away

`split_housing` sets aside 30 rows. Its fixed seed gives everyone the same split. Nothing looks at
those rows until the model has been chosen.

A random split is fine here because the rows have no dates. With real sales, train on older sales and
test on newer ones, because that is how the model would be used.

### Step 3 — Start simple

`compare` tries four models, simplest first:

1. **Predict the mean.** It ignores the home completely. Any useful model must beat it.
2. **Linear, area only.** How far does one feature get us?
3. **Linear, all features.** Are the other three worth adding?
4. **Random forest.** Is a more flexible model worth its extra complexity?

### Step 4 — Choose, then test once

The lowest cross-validated error wins. That model is fitted on all 120 training rows and scored once on
the test rows. If another model ever wins, training **stops without saving**, because this project can
only save the linear model.

📐 **The two error measures:**

$$\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}
\qquad
\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|$$

Here $n$ is the number of homes, $y_i$ is a home's real price, and $\hat{y}_i$ is its predicted price.

- **RMSE** squares each miss, averages the squares, then takes the square root. Large misses count more.
- **Mean absolute error (MAE)** is the average size of a miss, ignoring its direction.

### Step 5 — Save it, then predict or refuse

The saved file holds an intercept, four coefficients, and each feature's training range. A prediction
multiplies each feature by its coefficient and adds the results to the intercept. Before that, the code
checks every input and refuses any value outside its training range.

⚠️ **This check has a limit.** It looks at one feature at a time. A home can be inside all four ranges
and still be an unusual *combination*, such as five bedrooms in 46 square metres.

## 9. Running it

### Train

```bash
python -m house_prices.train
```

**Expected output:**

```text
training rows: 120   test rows: 30

cross-validated RMSE on the training rows (thousands)
  predict the mean        166.2
  linear, area only        44.2
  linear, all features     18.6
  random forest            35.9

chosen: linear, all features

test rows scored: 30 of 30
train RMSE: 17.9
test RMSE:  18.8
test MAE:   14.1

saved house_prices.json
```

**What this tells you:**

- **Area does most of the work.** It cuts the error from 166.2 to 44.2. The other three features cut it
  to 18.6, so they are worth keeping too.
- **The more complex model lost.** The random forest's error is about twice as large. It approximates a
  straight line with steps, and 120 rows are not enough to do that well. **This is not evidence that
  linear models suit real houses.** They win here because the data was made with a linear formula.
- **The model is not just memorising.** Its error is similar on the training rows (17.9), in
  cross-validation (18.6) and on the test rows (18.8).
- **There is little left to gain.** All three are close to the noise of 18.

⚠️ **When these numbers would mislead:**

- **Thirty test rows is a small exam.** A different split would give a somewhat different test error.
- **An average can hide a weak spot.** It could be good overall but poor for one kind of home.
- **The same error matters more for cheaper homes.** Missing by 18.8 is a much bigger share of a 115
  price than of a 770 price.
- **The test rows come from the same formula as the training rows.** A real market changes over time.
- **The test rows only count once.** If you change the model after seeing this result, you need new
  test data.

### Predict

```bash
python -m house_prices.predict --area-sqm 120 --bedrooms 3 --age-years 10 --distance-km 5
```

**Expected output:**

```text
estimated price: 441.4 thousand
```

This is one estimate, not a guaranteed price. Misses of 20 or more are normal.

### Ask about a home it cannot support

```bash
python -m house_prices.predict --area-sqm 900 --bedrooms 3 --age-years 10 --distance-km 5
```

**Expected output:**

```text
error: area_sqm=900 is outside the training range 45.2 to 209.5
```

The command also exits with status 1, so a script that calls it can tell it failed.

## 10. Testing

```bash
python -m pytest -q tests
```

Every test should pass.

**What is covered:** bad data; a repeatable split that shares no property; the linear model winning; its
coefficients being close to the public formula; predictions checked by hand; unsupported input; damaged
or changed model files; and both commands. One test compares the output in this README with the real
output, and another checks that the pinned versions match the rest of the repository.

**What is deliberately not covered:** accuracy on real homes, fairness, many users at once, and the
Docker image, which the automated checks do not build.

## 🔐 11. Security

- [x] There are no secrets to store
- [x] Every input is checked before use
- [x] The model is JSON, and its structure and numbers are checked when it is loaded
- [x] Dependencies are pinned, and the same versions are audited for the whole repository
- [x] The container makes predictions as a user without admin rights

**Threat model summary:** someone could replace the model file. Because it is JSON, loading it cannot
run code, and a damaged file is refused. **The checks cannot spot a valid file with false
coefficients**, so control who can change it. In production, use signed files or a trusted model store.

⚠️ **Fairness:** real house prices can reflect past discrimination, and location can stand in for
protected characteristics such as race. Real valuation tools may also be regulated. Check the current
rules where you work and ask a qualified lawyer. See [26 Responsible AI](../../../26-responsible-ai/README.md).

## 📈 12. Monitoring

This project has no live service. If you ran one, you would watch:

| Signal | Why it matters | Alert when |
| --- | --- | --- |
| Share of requests refused | Users may be asking about new kinds of homes | It rises well above its usual level |
| Typical value of each feature | The homes may have changed since training | It moves away from the training data |
| Error, once real prices are known | The only direct check that the model still works | It is clearly worse than the test error |
| Error by price band and area | An average can hide one badly served group | One group is much worse than the rest |

**Real prices arrive late**, often months after the estimate. Until then, the first two signals are
your only warning, and neither one measures accuracy.

**At larger scale:** each prediction is only a few multiplications, so it is unlikely to be the slow
part. Getting fresh, correct sale prices and retraining safely is much harder.

## 🔧 13. Troubleshooting

<details>
<summary><b>"No module named house_prices"</b></summary>

**Cause:** You are in a different folder.
**Fix:** Run the command from `projects/beginner/house-price-prediction`.
</details>

<details>
<summary><b>"No module named sklearn" or "pandas"</b></summary>

**Cause:** Your virtual environment is not active, or the dependencies are not installed.
**Fix:** Follow the [setup steps](#6-setup) again. Your prompt should start with `(.venv)`.
</details>

<details>
<summary><b>"No data file at …"</b></summary>

**Cause:** The project folder was copied out of the repository, so it cannot find the shared data.
**Fix:** Run it inside a full clone.
</details>

<details>
<summary><b>"no saved model"</b></summary>

**Cause:** You have not trained the model yet. Git does not store the saved model.
**Fix:** Run `python -m house_prices.train`.
</details>

<details>
<summary><b>"… is outside the training range"</b></summary>

**Cause:** This is deliberate. The model never saw a home like that.
**Fix:** Check for typing mistakes and wrong units, such as square feet instead of square metres. If
the value is right, the model cannot help. Do not remove the check; collect suitable data and retrain.
</details>

## 💰 14. Cost considerations

**What drives cost here:** almost nothing. Training and prediction both run on a laptop. In a real
project, the main costs would be collecting and checking sale prices, then watching the model.

**How to reduce it:** start with the simple model. Here, the random forest takes more computing and
gives worse results. Before paying for more data, check whether more data would actually help, using
[learning curves](../../../07-model-evaluation/04-learning-curves-and-baselines.md).

## 15. Deployment

### Local

Use the commands in [Running it](#9-running-it). This is a command-line tool, not a web service.

### Docker

Build it **from the root of the repository**, because the dataset is outside this folder:

```bash
docker build -f projects/beginner/house-price-prediction/Dockerfile -t house-prices .
docker run --rm --network none house-prices --area-sqm 120 --bedrooms 3 --age-years 10 --distance-km 5
```

The second command prints the same estimate as before. The model is trained while the image is built.
Predictions do not need the internet, so `--network none` turns off network access.

### Kubernetes and cloud

Not needed. Running a small command-line tool on a cluster would add work and no benefit.

## 16. Extension challenges

1. **Easier:** use cross-validation to find the average error for cheaper, mid-priced and more
   expensive homes. Use **only the training rows**. Which group has the largest error as a share of
   its price?
2. **Harder:** show a price range as well as one estimate. Build the range from cross-validation
   errors, then measure how often it contains the real price. Why should you not use errors from rows
   the model was fitted on?
3. **Hardest:** use a public dataset of real sales whose licence allows it. Split it by date. Does the
   linear model still win? How much worse is the error than with a random split?

## 🎤 17. Interview discussion points

<details>
<summary><b>"Walk me through this architecture."</b></summary>

The data is checked, then 30 of the 150 rows are locked away. Four models, from predicting the mean to
a random forest, are compared with five-fold cross-validation on the other 120 rows. The winner is
fitted on those 120 rows, tested once and saved as JSON with its training ranges. Predictions outside
those ranges are refused.

The main trade-off is flexibility. Only a linear model can be saved, so training stops if another model
wins. That is safer than quietly saving a worse model. A project that needed other models would need a
safe way to save them, and control over who can change the files.
</details>

<details>
<summary><b>"Why not choose the model with the best test score?"</b></summary>

Because the score would no longer be a fair estimate. If you compare many models on the same test rows,
one can win partly by luck, and its score will look better than it really is. Cross-validation on the
training rows makes the choice, so the test rows still show how the chosen model does on unseen homes.
The winner's cross-validation score can look slightly too good for the same reason, which is why you
still need the test rows.
</details>

<details>
<summary><b>"The random forest lost. Is it a worse algorithm?"</b></summary>

Not in general. This data was made with a straight-line formula, which is exactly what linear regression
assumes. The forest has to approximate that line in steps, using only 120 rows. On real sales, where
location and size can interact in complicated ways, it could win. The method to keep is comparing both
fairly, not the result from this dataset.
</details>

<details>
<summary><b>"What would break first at 100× scale?"</b></summary>

Not the predictions: each one is a few multiplications. With 100 times more requests, the first problem
would be everything around the model: it has no service, access control, logging or monitoring. With
100 times more data or more regions, the modelling assumptions would be at risk. One linear formula may
not suit every market, so check errors by region and over time before trusting the overall average.
</details>

<details>
<summary><b>"How do you know it works?"</b></summary>

It beats a simple baseline by a wide margin. Its error is similar on the training rows, in
cross-validation and on the test rows, and close to the known noise. Its coefficients are also close to
the formula that made the data, a check that is almost never possible with real data.

That only shows it works on **this synthetic data**. The test set has only 30 rows, and they come from
the same formula. For real homes, I would test on later sales, check errors for each group, and compare
it with the process people use today.
</details>

## ✅ 18. Key takeaways

- **Start with a baseline.** An error means little until you know what a simple guess would score.
- **Choose with cross-validation, then use the test rows once.**
- **A more complex model can be worse.** Test it; do not assume it is better.
- **Know the limits of your result.** Synthetic data says nothing about a real market.
- **Refusing is better than a confident guess**, but checking one feature at a time cannot catch every
  unusual home.
- **Avoid `pickle` when simple data will do**, and still control who can change the model file.

## 📚 19. References

- [Cross-validation: evaluating estimator performance — scikit-learn developers](https://scikit-learn.org/stable/modules/cross_validation.html) — verified 2026-12-01
- [Linear Models — scikit-learn developers](https://scikit-learn.org/stable/modules/linear_model.html) — verified 2026-12-01
- [Model persistence — scikit-learn developers](https://scikit-learn.org/stable/model_persistence.html) — verified 2026-12-01
- [pickle: Python object serialization — Python Software Foundation](https://docs.python.org/3/library/pickle.html) — verified 2026-12-01
- [Building best practices — Docker](https://docs.docker.com/build/building/best-practices/) — verified 2026-12-01

---

[🏠 Beginner Projects](../README.md) · [Project Catalog](../../../PROJECT_CATALOG.md) · [Repository Home](../../../README.md)
