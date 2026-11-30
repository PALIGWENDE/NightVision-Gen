# Image d'inférence et d'évaluation NightVision Gen (règle D4)
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY requirements.txt pyproject.toml README.md ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY configs ./configs
RUN pip install --no-cache-dir --no-deps -e .

# Données et modèles montés en volumes, jamais copiés dans l'image
VOLUME ["/app/data", "/app/models", "/app/reports"]

ENTRYPOINT ["python", "-m"]
CMD ["nightvision.cli.evaluate", "--help"]
