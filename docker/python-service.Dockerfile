FROM python:3.12-slim
ARG SERVICE
WORKDIR /app
COPY services/${SERVICE}/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY services/${SERVICE}/app ./app
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-5000}"]

