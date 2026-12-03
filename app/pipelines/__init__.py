from app.pipelines.student_impact import StudentImpactPipeline
from app.pipelines.overall_impact import MultinomialHabitsPipeline

student_impact_pipeline = StudentImpactPipeline()
multinomial_habits_pipeline = MultinomialHabitsPipeline()

PIPELINES = {
    "student_impact": student_impact_pipeline,
    "overall_impact_multinomial_habits": multinomial_habits_pipeline,
}
