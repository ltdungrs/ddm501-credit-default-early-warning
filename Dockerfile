# Two images from one file:
#   api       small, only serves predictions, runs as a normal user
#   pipeline  adds training, MLflow, tests and charts; also runs the MLflow server
FROM python:3.12-slim AS base
# LightGBM needs the OpenMP runtime, which the slim image does not have
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv
COPY requirements-api.txt .
RUN pip install --no-cache-dir --root-user-action=ignore -r requirements-api.txt

FROM base AS pipeline
# MLflow looks for a git program; the image has none and needs none
ENV GIT_PYTHON_REFRESH=quiet
COPY requirements.txt .
RUN pip install --no-cache-dir --root-user-action=ignore -r requirements.txt
COPY . .

FROM base AS api
COPY credit ./credit
COPY app ./app
RUN useradd --uid 1000 --no-create-home app
USER app
EXPOSE 8000
# /ready answers 503 without a usable model, so urllib raises and the check fails
HEALTHCHECK --interval=10s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/ready', timeout=4)"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
