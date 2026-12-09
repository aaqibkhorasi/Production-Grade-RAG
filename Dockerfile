FROM node:26-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.11-slim
WORKDIR /app
# Tags traces with the commit they came from (`unknown` when not passed).
ARG GIT_SHA=unknown
ENV GIT_SHA=$GIT_SHA
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Run as an unprivileged user. It owns /app so the index (chroma_db/) can be
# written; with a bind mount on Linux, the host directory must be writable by
# uid 1000 (`sudo chown -R 1000 chroma_db data`).
RUN useradd --create-home --uid 1000 app
COPY --chown=app:app . .
COPY --chown=app:app --from=web /web/dist ./web/dist
USER app
EXPOSE 8000
# Uvicorn rewrites the client address from X-Forwarded-For (used for per-IP
# rate limits) only for connections from FORWARDED_ALLOW_IPS, default
# 127.0.0.1. Behind a proxy or load balancer, set it to that proxy's address.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
