# E36 — Real macroeconomic temporal-shift adaptive-search experiment

This is a new real-data closed-loop experiment based on the **statsmodels U.S. macrodata** dataset (quarterly U.S. macroeconomic series, 1959–2009). It was added because the runtime cannot download the much larger ACS/Folktables microdata files.

## Setup
- Task: predict quarterly inflation with a fixed bank of 20 regression models (4 lagged-feature sets × 5 ridge strengths).
- Train era: before 1975. Search/scout era: 1975–1979.
- Declared decision environments: 1980s (dev), 1990s audit, 2000–2004 audit.
- Hidden temporal-shift evaluation: 2005–2009.
- Utility is bounded in [0,1]: `1 - min(abs(prediction error),2)/2`; paired gains are therefore in [-1,1], matching the bounded-evidence construction.
- Candidate proposals are local moves in the feature-set × regularization grid; an adoption changes the incumbent used for later proposals.
- Decision evidence is sampled with replacement from each frozen era-specific empirical pool, so guarantees are relative to those empirical distributions, exactly as in the existing public-data experiments.

## Scope
This experiment is genuinely real data and genuinely temporal shift, but it is **not Folktables/ACS** and should not be described as a population-level deployment study. It closes part of the realism gap without pretending the unavailable ACS experiment was run.
