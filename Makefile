.PHONY: install train api docker-build docker-run

install:
	pip install -r requirements.txt

train:
	python src/train.py --data "data/Life Expectancy Data.csv" --target "Life expectancy" --out models

api:
	python app.py

docker-build:
	docker build -t lifeexp-api:latest .

docker-run:
	docker run -p 5000:5000 lifeexp-api:latest
