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
ARG PACKAGE_VERSION=
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && if [ -n "$PACKAGE_VERSION" ]; then export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_MATGRAPHVERIFY="$PACKAGE_VERSION"; fi \
    && pip install --no-cache-dir . \
    && mkdir -p /tmp/mpl \
    && chmod 1777 /tmp/mpl

USER user

EXPOSE 8080

CMD ["sh", "-c", "exec matgraphverify serve --host 0.0.0.0 --port ${PORT:-8080} --checkpoint-dir artifacts/checkpoint --report-dir reports"]
