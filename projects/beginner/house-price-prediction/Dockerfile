# Build from the repository root, because the dataset is outside this folder:
#   docker build -f projects/beginner/house-price-prediction/Dockerfile -t house-prices .
FROM python:3.15-slim

# Keep the repository layout, so the code finds the dataset in the same place.
WORKDIR /app/projects/beginner/house-price-prediction
COPY projects/beginner/house-price-prediction/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY datasets/samples/housing.csv /app/datasets/samples/housing.csv
COPY projects/beginner/house-price-prediction/house_prices ./house_prices

# Train during the build, then run predictions as a user without admin rights.
RUN python -m house_prices.train && useradd --create-home --uid 1000 app
USER app
ENTRYPOINT ["python", "-m", "house_prices.predict"]
