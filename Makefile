.PHONY: install train test test-unit test-integration test-fast coverage lint format typecheck run run-prod demo clean help

# Переменные
PYTHONPATH = .
API_KEY ?= dev-secret-key
PORT ?= 8000

install:
	pip install -r requirements.txt

train:
	PYTHONPATH=$(PYTHONPATH) python -c "from src.creative.dataset import save_dataset; from src.creative.classifier import get_classifier; import pandas as pd; df = save_dataset('data/synthetic_ads.csv'); clf = get_classifier(df); clf.save('models/classifier.joblib'); print('Model saved to models/classifier.joblib')"

test:
	PYTHONPATH=$(PYTHONPATH) python -m pytest tests/ -v

test-unit:
	PYTHONPATH=$(PYTHONPATH) python -m pytest tests/ -v -m "unit"

test-integration:
	PYTHONPATH=$(PYTHONPATH) python -m pytest tests/ -v -m "integration"

test-fast:
	PYTHONPATH=$(PYTHONPATH) python -m pytest tests/ -v -m "not slow" -x

coverage:
	PYTHONPATH=$(PYTHONPATH) python -m pytest tests/ --cov=src --cov-report=term-missing --cov-report=html:coverage_html
	@echo "Coverage report: coverage_html/index.html"

lint:
	ruff check src/ tests/

format:
	ruff format src/ tests/

typecheck:
	mypy src/ --ignore-missing-imports

run:
	PYTHONPATH=$(PYTHONPATH) API_KEY=$(API_KEY) uvicorn src.api.main:app --host 0.0.0.0 --port $(PORT) --reload

run-prod:
	PYTHONPATH=$(PYTHONPATH) API_KEY=$(API_KEY) uvicorn src.api.main:app --host 0.0.0.0 --port $(PORT) --workers 4

demo:
	PYTHONPATH=$(PYTHONPATH) python examples/three_full_examples.py

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache coverage_html .coverage

help:
	@echo "Доступные команды:"
	@echo "  make install        - установить зависимости"
	@echo "  make train          - обучить и сохранить модель"
	@echo "  make test           - все тесты"
	@echo "  make test-unit      - только unit тесты"
	@echo "  make test-integration - только интеграционные тесты"
	@echo "  make test-fast      - быстрые тесты (без slow)"
	@echo "  make coverage       - тесты + coverage report"
	@echo "  make lint           - проверка стиля кода"
	@echo "  make format         - автоформатирование"
	@echo "  make typecheck      - проверка типов (mypy)"
	@echo "  make run            - запуск API сервера (dev)"
	@echo "  make run-prod       - запуск API сервера (prod, 4 workers)"
	@echo "  make demo           - запуск трёх полных примеров"
	@echo "  make clean          - очистка кэша и артефактов"
