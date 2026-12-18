FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/mpl \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/user \
    PATH="/home/user/.local/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    libexpat1 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY --chown=user:user pyproject.toml README.md ./
COPY --chown=user:user src ./src
COPY --chown=user:user artifacts/checkpoint ./artifacts/checkpoint
COPY --chown=user:user reports ./reports

# Install CPU-only PyTorch first to avoid multi-GB CUDA wheels on Spaces, then install the package.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir . \
    && mkdir -p /tmp/mpl \
    && chmod 1777 /tmp/mpl

USER user

EXPOSE 7860

CMD ["matgraphverify", "serve", "--host", "0.0.0.0", "--port", "7860", "--checkpoint-dir", "artifacts/checkpoint", "--report-dir", "reports"]
