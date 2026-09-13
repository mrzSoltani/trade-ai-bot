FROM python:3.12-slim
WORKDIR /app
COPY services/rl-lab/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY services/rl-lab/app ./app
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "5005"]

