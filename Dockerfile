# Forecast API image. Build after `python -m rda.train` has written artifacts/.
FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir pandas pyarrow fastapi uvicorn
COPY src/rda/__init__.py src/rda/service.py ./rda/
COPY api/app.py ./app.py
COPY artifacts/forecast.parquet ./artifacts/forecast.parquet
RUN useradd -m appuser
USER appuser
ENV RDA_FORECAST_PATH=/app/artifacts/forecast.parquet
EXPOSE 8000
# RDA_API_KEY is injected at run time (Key Vault reference), never baked into the image
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
