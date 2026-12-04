from app.pipelines.overall_impact import MultinomialHabitsPipeline
from app.pipelines.regression import RegressionPipeline
from app.pipelines.student_impact import StudentImpactPipeline

REGRESSION_TARGETS = ["mental_health_index", "academic_performance_gpa", "perceived_stress_score"]
REGRESSION_MODELS = ["linear_regression", "xgboost"]

student_impact_pipeline = StudentImpactPipeline()
multinomial_habits_pipeline = MultinomialHabitsPipeline()
regression_pipelines = {
    (target, model): RegressionPipeline(target, model)
    for target in REGRESSION_TARGETS
    for model in REGRESSION_MODELS
}

PIPELINES = {
    "student_impact": student_impact_pipeline,
    "overall_impact_multinomial_habits": multinomial_habits_pipeline,
    **{f"{target}_{model}": p for (target, model), p in regression_pipelines.items()},
}