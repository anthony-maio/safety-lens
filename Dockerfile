FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    GRADIO_ANALYTICS_ENABLED=False \
    SAFETY_LENS_DEVICE=cpu

RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY requirements.txt ./
RUN python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install -r requirements.txt
COPY pyproject.toml README.md LICENSE ./
COPY safety_lens ./safety_lens
RUN python -m pip install --no-deps .
COPY app.py ./
USER app
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/config', timeout=3)"
CMD ["python", "app.py"]
