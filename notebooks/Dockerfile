FROM python:3.11-slim

# Evita logs de bytecode y fuerza stdout inmediato
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Instala dependencias del sistema mínimas
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copia código y modelos
COPY app.py ./app.py
COPY models ./models

EXPOSE 5000

# Gunicorn para producción (1 worker por simplicidad)
CMD ["gunicorn", "-w", "1", "-b", "0.0.0.0:5000", "app:app"]
