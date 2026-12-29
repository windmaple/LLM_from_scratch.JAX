FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    unzip \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

COPY pyproject.toml /app/pyproject.toml
COPY gpt2_pathways /app/gpt2_pathways
COPY tests /app/tests
RUN pip install --no-deps -e /app

# Pre-warm tiktoken GPT-2 BPE vocabulary into the image so pods do not need
# outbound downloads at training start.
RUN python3 -c "import tiktoken; tiktoken.get_encoding('gpt2')"

ENTRYPOINT ["python3", "-m", "gpt2_pathways.train"]
