# Schemas

This directory contains Pydantic request and response models for the API.
Organize models by endpoint so each router can import the contracts it uses
without keeping all API schemas in one file.

## Adding schemas

Create a module named for the endpoint, such as `another_task.py`, and define
its request and response models there. Use explicit field types and useful
descriptions so input validation and the generated OpenAPI documentation stay
clear. Import those models from the corresponding module in `app/routers/`.

The `prediction.py` module defines the request and response contract for
`POST /predict`.
`overall_impact.py` defines the input contract for
`POST /predict/overall-impact/multinomial-logistic-regression-habits`.
