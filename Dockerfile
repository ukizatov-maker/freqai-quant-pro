FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir flask requests numpy lightgbm scikit-learn
WORKDIR /app
COPY mexc_app.py .
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
CMD ["python","mexc_app.py"]
