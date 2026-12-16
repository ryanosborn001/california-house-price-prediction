# California house price prediction: from linear regression to a stacked XGBoost + neural network

Predicting the median house price of California census districts from location, housing and income data. The project goes from simple baselines up to a stacked ensemble, and compares every model on in-sample and out-of-sample error in the original dollar scale.

**[Read the full report](https://ryanosborn001.github.io/california-house-price-prediction/)** · **Tools:** R, tidymodels, caret, XGBoost, keras3 (TensorFlow), FNN, Quarto

**Built:** September 2026 · Statistical Machine Learning, Monash University

![Out-of-sample results for every model](docs/img/model_comparison.png)

## Results

Out-of-sample figures are from 5-fold cross-validation (linear models and best model) or an 80/20 split (baseline neural networks), on 15,480 training districts. Prices are in US dollars.

| Model | Out-of-sample RMSE | Out-of-sample MAE | Out-of-sample R² |
|---|---:|---:|---:|
| Linear regression (all predictors) | 86,548 | 51,061 | 0.437 |
| Polynomial in median income (degree 3) | 67,564 | 46,371 | 0.657 |
| Neural network, 1 hidden layer (16) | 58,667 | 42,064 | 0.747 |
| Neural network, 2 hidden layers (64, 32) | 54,995 | 37,918 | 0.778 |
| XGBoost with engineered features | 40,022 | 24,376 | 0.880 |
| Neural network with engineered features | 40,922 | 24,815 | 0.874 |
| **Blend: 0.65 x XGBoost + 0.35 x neural network** | **39,691** | **24,027** | **0.882** |

The final blend halves the RMSE of the linear baseline and explains 88% of the variance in out-of-fold price.

## Approach

1. **Baselines.** Linear regression with one-hot `ocean_proximity` and log price, then a polynomial term in median income, the strongest single predictor.
2. **Neural networks.** Feed-forward networks (ReLU, He initialisation) trained on standardised inputs, first with one hidden layer, then two.
3. **Feature engineering (no prices used).** Per-household ratios, logs of skewed counts, income interactions, coordinates rotated by 15 to 60 degrees so trees can split along the coastline, distances to 12 major cities, and distance to an approximate coastline.
4. **Neighbourhood price features.** Prices are strongly spatially autocorrelated, so each district gets summaries of its nearest training districts' prices. To prevent target leakage these are built leave-one-out for training rows and rebuilt inside every cross-validation fold.
5. **Models and blend.** XGBoost (averaged over 3 seeds) and a deeper network with dropout and early stopping (averaged over 5 seeds). The blend weight is chosen on out-of-fold R². Predictions are clipped to the censored price range (US$14,999 to US$500,001).

## Data issues handled

* **Missing `total_bedrooms`:** imputed from `total_rooms` using the training median bedroom-to-room ratio, with a missing-value flag.
* **Censoring:** income is capped at 15, house age at 52 and price near US$500,000, so cap flags are added and predictions are clipped.
* **Skew:** population, households and room counts are log-transformed.

## Repository layout

```
house_price_prediction.qmd   the full analysis (Quarto, R)
data/                        x_train_houses.csv, y_train_houses.csv, x_test_houses.csv
docs/index.html              rendered report (served by GitHub Pages)
```

## Why I built this

This was a Kaggle-style competition in my Statistical Machine Learning unit at
Monash. I wanted to see how far careful feature engineering could push a
well-known dataset, rather than just reaching for bigger models. The biggest gain
came from using neighbouring districts' prices, and the hardest part was building
those features without leaking the answer into the cross-validation.

## What I'd do next

Tune the hyperparameters properly (they were set by hand), swap the approximate
coastline for real geographic data, and test whether the neighbour-price approach
holds up on current Melbourne property data.

## Run it

Requires R 4.3+ with Quarto, and a working keras3 / TensorFlow installation (`keras3::install_keras()`).

```r
install.packages(c("keras3", "tidyverse", "GGally", "caret", "xgboost", "parsnip",
                   "Matrix", "rsample", "tidymodels", "FNN", "readr", "geosphere"))
```

```bash
quarto render house_price_prediction.qmd
```

The full render takes about 5 minutes on a laptop and writes `submission.csv` with predictions for the 5,160 test districts.

## Notes

* Test-set labels were held by a Kaggle-style competition, so the cross-validation figures are the out-of-sample estimates.
* City and coastline coordinates are approximate, and hyperparameters were set by hand rather than tuned.
* Data: the California Housing dataset (1990 US Census), as provided for a Monash University statistical machine learning assignment.

AI use: Claude was used to help troubleshoot errors and refine code, as noted in the report.
