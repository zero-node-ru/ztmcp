FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8890

RUN pip install --no-cache-dir "curl_cffi>=0.7,<1"

WORKDIR /app
COPY app.py /app/app.py

EXPOSE 8890
CMD ["python", "/app/app.py"]
