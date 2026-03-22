FROM python:3.11-slim

WORKDIR /app

# Install tesseract-ocr and poppler for PDF to image conversion
RUN apt-get update && apt-get install -y \
    tesseract-ocr \
    tesseract-ocr-nor \
    tesseract-ocr-deu \
    tesseract-ocr-fra \
    tesseract-ocr-spa \
    tesseract-ocr-por \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/

EXPOSE 8080

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8080"]
