"""Shared embedding function for ingest.py and rag.py.

Chroma's default embedding model (all-MiniLM-L6-v2, ~80 MB) normally downloads
to ~/.cache. On Render only the project folder survives from the build to the
running service, so the model was re-downloaded on every cold start, which made
the first chat reply after the service woke up take over a minute. Keeping the
model inside the project means the build step (python ingest.py) downloads it
once and the running service reuses it.
"""

from pathlib import Path

from chromadb.utils import embedding_functions
from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

MODEL_DIR = Path(__file__).parent / ".models" / ONNXMiniLM_L6_V2.MODEL_NAME


def get_embedding_function():
    ONNXMiniLM_L6_V2.DOWNLOAD_PATH = MODEL_DIR
    return embedding_functions.DefaultEmbeddingFunction()
