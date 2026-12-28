# FreeFlow backend

FreeFlow is a self-hosted image labeling and dataset versioning platform with
COCO, YOLO, and Pascal VOC import and export. This Python distribution includes
the FastAPI application, dataset worker, and Alembic migrations.

Install on Python 3.12 or newer:

```sh
python3.12 -m pip install freeflow-labeling
```

Provision PostgreSQL and an S3-compatible bucket. Configure
`FREEFLOW_DATABASE_URL`, `FREEFLOW_JWT_SECRET`, `FREEFLOW_S3_ENDPOINT`,
`FREEFLOW_S3_ACCESS_KEY`, `FREEFLOW_S3_SECRET_KEY`, and `FREEFLOW_S3_BUCKET`
in the environment. Use a unique JWT secret and credentials for your deployment.
Apply migrations, then start the API:

```sh
python -m freeflow.migrate
FREEFLOW_CREATE_SCHEMA=false python -m uvicorn --factory freeflow.main:app_factory
```

Run `python -m freeflow.worker` in a separate process with the same database
and storage settings to build dataset versions. API docs are served at
`http://127.0.0.1:8000/docs`.

Use the [Docker quick start](https://github.com/yassienashrafwasfy/freeflow#quick-start)
for the full stack with the React UI, PostgreSQL, MinIO, and the optional Rust
accelerator.
