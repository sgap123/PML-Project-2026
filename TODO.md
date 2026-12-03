# Project TODO

The modeling workflow in `notebooks/config.py` defines four targets:
`overall_impact` (classification), `mental_health_index`,
`academic_performance_gpa`, and `perceived_stress_score` (regression).

## Completed

- [x] Document dataset download options and shared split generation in
  `data/README.md`.
- [x] Add reusable dataset download and split-generation commands under
  `notebooks/lib/data/`.
- [x] Add the shared `BaseModel`, estimator examples, and starter templates for
  classification and regression.

## EDA refactor

- [ ] Refactor `notebooks/student_impact_EDA.ipynb` to consistently use
  `INPUT_FEATURES` and `TARGETS` from `notebooks/config.py`.
- [ ] Treat the three regression targets as outcomes, not input features.
  Update feature summaries, predictor analyses, and any model-related plots to
  avoid target leakage; analyze relationships among outcomes separately when
  useful.
- [ ] Revisit the EDA conclusions, plots, and preprocessing recommendations
  against the current four-target setup.

## Model training and artifacts

- [ ] Train and evaluate one classifier for `overall_impact` and one
  regression model for each of the three regression targets using the shared
  split indices.
- [ ] Save each complete fitted preprocessing-and-estimator pipeline under
  `models/<target>/model.joblib` and document metrics and reproducible
  artifact-generation steps.
- [ ] Verify each saved artifact reloads and produces the expected prediction
  shape; classification should also provide class probabilities.

## API migration (partially implemented)

The current app exposes the legacy `/predict` endpoint through
`StudentImpactPipeline`, defaults to `models/model.pkl`, and accepts the three
regression targets in its request schema. A separate
`/predict/overall-impact/multinomial-logistic-regression-habits` endpoint
serves the habits classifier using the configured input features;
the regression targets do not yet have endpoints.

- [ ] Update the request schema to accept only the configured input features;
  remove `mental_health_index`, `academic_performance_gpa`, and
  `perceived_stress_score` as request features because they are targets.
- [ ] Replace the legacy single-target pipeline with registered pipelines for
  all four targets, using the training artifact layout and explicit
  target-specific model paths.
- [ ] Define routes and response schemas for classification and regression,
  including class probabilities for `overall_impact`.
- [ ] Align validation, field names, and boolean/category handling with
  `notebooks/config.py`.
- [ ] Update startup loading, health/readiness checks, API documentation, and
  Docker guidance for all four models and missing-artifact behavior.
- [ ] Add API tests that cover each target and verify the new request contract;
  run an end-to-end smoke test with the saved model artifacts.
