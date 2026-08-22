# Financial Document Q&A & Research Assistant
#
# A single, simple image per section 2 of the project spec (no
# unnecessary multi-stage builds or microservices) that runs either
# the Streamlit app or the FastAPI backend, selected via CMD/override
# in docker-compose.yml. Added only now, in Phase 10, per section 31:
# "Docker is a later-stage feature... after the application works
# locally."

FROM python:3.11-slim

# libgomp1 is required at runtime by PyTorch (a transitive dependency
# of sentence-transformers); build-essential covers the rare case a
# dependency needs to compile from source on an architecture without
# a prebuilt wheel.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Installed as its own layer, before the rest of the source is copied
# in, so Docker's build cache can skip this (slow: torch, chromadb,
# sentence-transformers) step on rebuilds that only change app code.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# The vector index, uploaded PDFs, and chunk files all live under
# these paths -- mount volumes over them (see docker-compose.yml) so
# a container restart doesn't lose the indexed knowledge base.
VOLUME ["/app/data", "/app/chroma_db"]

EXPOSE 8501

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
