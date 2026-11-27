# cobol-eval-sandbox: isolated GnuCOBOL + Python 3 runtime for differential testing.
# Untrusted generated code (COBOL and Python) is ONLY ever compiled/executed here.
FROM debian:bookworm-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    COB_LS_FIXED=0 \
    COB_LS_NULLS=0

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        gnucobol \
        python3 \
        python3-pytest \
        coreutils \
        diffutils \
 && rm -rf /var/lib/apt/lists/* \
 && cobc --version | head -n 1 \
 && python3 --version

# Unprivileged runner; workspace is bind-mounted per task at /work.
RUN useradd --create-home --uid 10001 runner \
 && mkdir -p /work \
 && chown runner:runner /work

COPY harness.py /opt/harness/harness.py

USER runner
WORKDIR /work

ENTRYPOINT ["python3", "/opt/harness/harness.py"]
