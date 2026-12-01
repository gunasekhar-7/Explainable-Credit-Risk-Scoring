FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code
COPY src ./src
COPY scripts ./scripts
COPY README.md ./

# Copy data (and train from synthetic_sample.csv if pre-trained artifacts are absent, e.g. in CI)
COPY data ./data
RUN if [ ! -f data/processed/champion.json ]; then python scripts/train.py && rm -rf mlruns results; fi

EXPOSE 8000

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
