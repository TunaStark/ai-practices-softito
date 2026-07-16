# Tiny gateway image: official nginx on alpine (nginx has no glibc-wheel
# problem, so alpine's small size is a pure win here).
FROM nginx:1.27-alpine

# Replace the default site with our routing config.
COPY gateway/nginx.conf /etc/nginx/nginx.conf

# curl for the compose healthcheck.
RUN apk add --no-cache curl

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD curl -fs http://localhost:8080/health || exit 1
