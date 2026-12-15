FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2

RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-serve.txt constraints-py312-linux.txt ./
RUN pip install --no-cache-dir -r requirements-serve.txt -c constraints-py312-linux.txt

COPY advanced.py api.py longitudinal.py model_bundle.py shift_simulation.py ./
RUN python model_bundle.py && chmod 0444 artifacts/serve/bundle.json

USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
