FROM runpod/pytorch:1.2.0-cu1300-torch280-ubuntu2404

WORKDIR /app

ENV HF_HOME=/runpod-volume/huggingface-cache
ENV HF_HUB_CACHE=/runpod-volume/huggingface-cache/hub

RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --ignore-installed cryptography && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu124

COPY handler.py .

CMD ["python", "-u", "handler.py"]
