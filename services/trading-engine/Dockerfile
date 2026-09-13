FROM python:3.12-slim
WORKDIR /app
COPY services/trading-engine/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY services/trading-engine/app ./app
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "5002"]

