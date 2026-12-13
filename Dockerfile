FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ app/
COPY run.py .
COPY models/onnx/ models/onnx/
COPY models/banks/ models/banks/
COPY samples/ samples/

RUN mkdir -p processed uploads data models/support models/cache

ENV PORT=5000 \
    DATA_DIR=/app/data \
    PYTHONUNBUFFERED=1

EXPOSE 5000

CMD ["python", "run.py"]
