# Routers

Each module in this directory groups the HTTP routes for an endpoint or
closely related set of endpoints. Keep request handling and HTTP status codes
here, and delegate model-specific work to a pipeline in `app/pipelines/`.

## Adding an endpoint

1. Create a router module, for example `another_task.py`, and define an
   `APIRouter`.
2. Import the endpoint's request and response models from `app/schemas/`.
3. Call the matching pipeline instance from `app/pipelines/`.
4. Include the router in `app/main.py` with `app.include_router(...)`.

Keep the public route path stable unless an API change is intended. The
`/predict` route currently uses the student-impact pipeline.
`/predict/overall-impact/multinomial-logistic-regression-habits` serves the
multinomial habits model separately.
