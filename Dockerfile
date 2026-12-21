FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt requirements-advanced.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY airsense ./airsense
RUN useradd -m airsense && mkdir -p /app/data/hyderabad/pollutant_artifacts /app/data && chown -R airsense:airsense /app
USER airsense
EXPOSE 8000
CMD ["python","-m","uvicorn","airsense.api:app","--host","0.0.0.0","--port","8000"]
