from app.pipelines.student_impact import StudentImpactPipeline

student_impact_pipeline = StudentImpactPipeline()

PIPELINES: dict[str, StudentImpactPipeline] = {
    "student_impact": student_impact_pipeline,
}
