param(
    [string]$Command = "help"
)

$env:PYTHONPATH = "."

switch ($Command) {
    "install" {
        pip install -r requirements.txt
    }
    "train" {
        python -c "from src.creative.dataset import save_dataset; from src.creative.classifier import get_classifier; df = save_dataset('data/synthetic_ads.csv'); clf = get_classifier(df); clf.save('models/classifier.joblib'); print('Model saved to models/classifier.joblib')"
    }
    "test" {
        python -m pytest tests/ -v
    }
    "test-unit" {
        python -m pytest tests/ -v -m "unit"
    }
    "test-integration" {
        python -m pytest tests/ -v -m "integration"
    }
    "test-fast" {
        python -m pytest tests/ -v -m "not slow" -x
    }
    "coverage" {
        python -m pytest tests/ --cov=src --cov-report=term-missing --cov-report=html:coverage_html
        Write-Host "Coverage report: coverage_html/index.html"
    }
    "lint" {
        ruff check src/ tests/
    }
    "format" {
        ruff format src/ tests/
    }
    "typecheck" {
        mypy src/ --ignore-missing-imports
    }
    "run" {
        $env:API_KEY = "dev-secret-key"
        uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
    }
    "run-prod" {
        $env:API_KEY = "dev-secret-key"
        uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 4
    }
    "demo" {
        python examples/three_full_examples.py
    }
    "clean" {
        Get-ChildItem -Recurse -Directory -Filter "__pycache__" -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force
        Get-ChildItem -Recurse -File -Filter "*.pyc" -ErrorAction SilentlyContinue | Remove-Item -Force
        if (Test-Path .pytest_cache) { Remove-Item -Recurse -Force .pytest_cache }
        if (Test-Path coverage_html) { Remove-Item -Recurse -Force coverage_html }
        if (Test-Path .coverage) { Remove-Item -Force .coverage }
        Write-Host "Cleaned."
    }
    "help" {
        $helpText = @"

Usage: .\run.ps1 <command>

Commands:
  install          Install dependencies
  train            Train and save the model
  test             Run all tests
  test-unit        Run unit tests only
  test-integration Run integration tests only
  test-fast        Run fast tests, skip slow
  coverage         Run tests with coverage report
  lint             Check code style with ruff
  format           Auto-format with ruff
  typecheck        Type check with mypy
  run              Start API server (dev, reload)
  run-prod         Start API server (prod, 4 workers)
  demo             Run three full examples
  clean            Remove caches and artifacts

"@
        Write-Host $helpText
    }
    default {
        Write-Host "Неизвестная команда: $Command"
        Write-Host "Используйте: .\run.ps1 help"
    }
}
