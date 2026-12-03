# Pipelines

This directory contains model-specific loading and inference logic. Each
pipeline owns its model path, loads its model, and exposes the prediction
behavior used by its endpoint.

## Adding a pipeline

1. Add a module for the task, such as `another_task.py`, with a pipeline class.
2. Create and export one pipeline instance in `__init__.py`.
3. Add that instance to `PIPELINES`. The app uses this registry to load models
   during startup and to report health.
4. Configure its model path with a task-specific environment variable. Keep
   model paths separate when pipelines use different model files.
5. Connect the instance to the corresponding endpoint router.

The existing student-impact pipeline uses `STUDENT_IMPACT_MODEL_PATH`; it falls
back to `MODEL_PATH` for compatibility.

The multinomial habits pipeline uses `OVERALL_IMPACT_MULTINOMIAL_HABITS_MODEL_PATH` and defaults to
`models/overall_impact/multinomial_logistic_regression_api.joblib`.
