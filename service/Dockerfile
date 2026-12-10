FROM python:3.11-slim

WORKDIR /app
COPY service/requirements.txt /app/service/requirements.txt
RUN pip install --no-cache-dir -r /app/service/requirements.txt

COPY src /app/src
COPY artifacts /app/artifacts
COPY service/app.py /app/service/app.py
COPY pyproject.toml /app/pyproject.toml

ENV PYTHONPATH=/app/src
EXPOSE 8000

CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]
