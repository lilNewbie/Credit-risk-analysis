# Credit Risk Analysis: Effect of Revolving Credit Utilization on Default Risk

A Bayesian causal inference project examining whether higher revolving credit utilization increases the probability of serious loan delinquency, controlling for borrower age.

**Course:** Foundations of Data Science  
**Authors:** Alan Jacob Anil, Aleena Bosco Kurumthottam, Shaahid Ahmed Nadeem

---

## Research Question

> Does having a higher revolving utilization ratio increase default risk, controlling for age?

---

## Key Finding

**Yes.** A one standard deviation increase in revolving credit utilization multiplies the odds of serious delinquency by approximately **2.49x** (89% HDI: 2.34–2.66), after controlling for borrower age. The posterior probability that utilization has a positive effect on default risk is **100%**.

---


---

## Dataset

**Give Me Some Credit** — Kaggle Competition  
Source: https://www.kaggle.com/competitions/GiveMeSomeCredit/data

- 10,000 data points sampled from 150,000+ real borrower observations
- Key variables used:
  - `RevolvingUtilizationOfUnsecuredLines` — Treatment (X): fraction of revolving credit in use
  - `SeriousDlqin2yrs` — Outcome (Y): binary indicator of 90+ day delinquency within 2 years
  - `age` — Confounder (A): borrower age in years

---

## Causal Model

A directed acyclic graph (DAG) encodes the assumed causal structure:

```
Age (A) ──→ Revolving Utilization (X) ──→ Default Risk (Y)
    └─────────────────────────────────────→
```

Age confounds the relationship between utilization and default, creating a backdoor path (X ← A → Y) that must be blocked for valid causal inference.

---

## Statistical Model

Bayesian logistic regression with weakly informative priors:

```
Y_i | X_i, A_i ~ Bernoulli(p_i)
logit(p_i) = β₀ + βₓ·X_i + β_A·A_i

β₀, βₓ, β_A ~ Normal(0, 5²)
```

All variables are standardized before modeling.

---

## Methods & Pipeline

1. **Prior Predictive Simulation** — Verified that Normal(0, 5²) priors yield realistic, data-dominated inference
2. **Model Validation on Simulated Data** — Confirmed parameter recovery (all true values within posterior 94% HDI, R-hat = 1.0)
3. **Data Preparation** — Clipped utilization at 99th percentile, standardized predictors, dropped missing values; 10,000-observation sample used
4. **Posterior Inference** — PyMC NUTS sampler, 2 chains × 2,000 draws (1,000 tuning); target_accept = 0.95
5. **Diagnostics** — R-hat = 1.0, ESS bulk/tail > 2,000 for all parameters, no divergences
6. **Posterior Predictive Checks** — Predicted default rate (6.54%) matches observed exactly; strong calibration

---

## Results

| Parameter | Posterior Mean | 89% HDI |
|-----------|---------------|---------|
| β₀ (Intercept) | -3.125 | [-3.215, -3.038] |
| βₓ (Utilization effect) | 0.913 | [0.850, 0.979] |
| β_A (Age effect) | -0.208 | [-0.282, -0.136] |

**Odds Ratio for utilization:** 2.49 (89% HDI: 2.34–2.66)  
**Practical effect:** Moving from the 25th to 75th percentile of utilization increases default odds by **4.01x**

---

## Dependencies

```bash
pip install pymc arviz pandas numpy matplotlib scipy graphviz
```

| Package | Purpose |
|---------|---------|
| `pymc` | Bayesian modeling & MCMC sampling |
| `arviz` | Posterior diagnostics & visualization |
| `pandas` / `numpy` | Data manipulation |
| `matplotlib` | Plotting |
| `graphviz` | DAG visualization |
| `scipy` | Statistical utilities |

---

## Usage

1. Download the dataset from [Kaggle](https://www.kaggle.com/competitions/GiveMeSomeCredit/data) and place `cs-training.csv` in a `data/` folder.
2. Install dependencies (see above).
3. Run `project_FDS_Final.ipynb` top to bottom.

---

## Limitations

- Only age is controlled for as a confounder — income, employment status, and financial literacy are unmeasured
- Linear log-odds relationship assumed (no threshold effects modeled)
- Cross-sectional data: temporal ordering between utilization and default is not directly observed
- Homogeneous treatment effects assumed across all borrower subgroups
- Results from a single dataset; external validity across time periods and geographies is uncertain

---

## References

- Gambetti, E., & Ferrante, F. R. (2022). Credit risk and consumer behavior. *Journal of Monetary Economics*. https://www.sciencedirect.com/science/article/pii/S0304393222400722
- FDIC Risk Review. https://www.fdic.gov/media/168331
