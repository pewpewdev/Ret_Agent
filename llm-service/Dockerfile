FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY llm_server.py .

CMD ["uvicorn", "llm_server:app", "--host", "0.0.0.0", "--port", "8001"]