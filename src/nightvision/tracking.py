"""Suivi des expériences (règle D3) : console par défaut, MLflow en option."""

from __future__ import annotations

from typing import Any, Protocol


class MetricLogger(Protocol):
    """Interface de journalisation dont dépend l'entraînement (inversion des dépendances)."""

    def log_params(self, params: dict[str, Any]) -> None:
        """Enregistre les hyperparamètres."""
        ...

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        """Enregistre les métriques d'un pas."""
        ...


class ConsoleLogger:
    """Affiche les métriques dans le terminal."""

    def log_params(self, params: dict[str, Any]) -> None:
        """Affiche les hyperparamètres."""
        print(f"[params] {params}")

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        """Affiche les métriques."""
        formatted = " ".join(f"{k}={v:.4f}" for k, v in metrics.items())
        print(f"[step {step}] {formatted}")


class MlflowLogger:
    """Envoie les paramètres et les métriques à MLflow (``pip install mlflow``)."""

    def __init__(self, experiment: str, run_name: str) -> None:
        """Démarre un run MLflow."""
        import mlflow

        self._mlflow = mlflow
        mlflow.set_experiment(experiment)
        mlflow.start_run(run_name=run_name)

    def log_params(self, params: dict[str, Any]) -> None:
        """Enregistre les hyperparamètres, aplatis."""
        self._mlflow.log_params(_flatten(params))

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        """Enregistre les métriques."""
        self._mlflow.log_metrics(metrics, step=step)


def _flatten(params: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Aplatit un dictionnaire imbriqué : {'a': {'b': 1}} → {'a.b': 1}."""
    flat = {}
    for key, value in params.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat
