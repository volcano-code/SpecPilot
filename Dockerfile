# syntax=docker/dockerfile:1
# CI resolves this official tag to its observed registry digest before building.
# Python build/runtime transitive dependencies are recorded, not fully locked.
ARG PYTHON_BASE=python:3.12-slim-bookworm
FROM ${PYTHON_BASE} AS wheels

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /build
COPY pyproject.toml README.md LICENSE ./
COPY specpilot ./specpilot
RUN python -m pip wheel --no-cache-dir --wheel-dir /wheels '.[service]'

FROM ${PYTHON_BASE} AS service
ARG PYTHON_BASE
ARG SPECPILOT_VERSION=unknown
ARG VCS_REF=unknown
LABEL org.opencontainers.image.title="SpecPilot authenticated service" \
      org.opencontainers.image.version="${SPECPILOT_VERSION}" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.base.name="${PYTHON_BASE}" \
      org.opencontainers.image.licenses="MIT"
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
    CUDA_VISIBLE_DEVICES=""
COPY --from=wheels /wheels /wheels
RUN python -m pip install --no-cache-dir --no-index --find-links /wheels 'specpilot-infra[service]' \
    && rm -rf /wheels \
    && groupadd --gid 10001 specpilot \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin specpilot \
    && mkdir -p /config /state \
    && chown 10001:10001 /state \
    && chmod 0700 /state
WORKDIR /state
USER 10001:10001
STOPSIGNAL SIGTERM
# This deployment contract uses the managed command's default loopback port.
HEALTHCHECK --interval=5s --timeout=2s --start-period=5s --retries=3 \
    CMD ["python", "-c", "import urllib.request; r = urllib.request.urlopen('http://127.0.0.1:18080/readyz', timeout=1); assert r.status == 200"]
ENTRYPOINT ["python", "-m", "specpilot", "service", "managed"]
CMD ["--config", "/config/service.json", "--state-dir", "/state", "--port", "18080"]
