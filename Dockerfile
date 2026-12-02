FROM runpod/pytorch:1.4.1-cu1300-torch2121-ubuntu2404

# Install system dependencies if needed
RUN apt-get update --yes && \
    DEBIAN_FRONTEND=noninteractive apt-get install --yes --no-install-recommends \
        p7zip-full \
        git \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /root/qwen_ft

COPY data/primevul.7z data/primevul.7z

RUN --mount=type=bind,source=qwen_ft/requirements.txt,target=/tmp/requirements.txt \
    pip install --no-cache-dir -r /tmp/requirements.txt

RUN pip install --no-cache-dir flash-attn==2.8.3.post1+cu.13.0.torch.2.12 --extra-index-url https://wheels.astral.sh/simple/cu130/

# Keep default RunPod entrypoint (starts SSH and JupyterLab)
COPY qwen_ft/container_startup.sh startup.sh
RUN chmod +x startup.sh
CMD ["./startup.sh"]