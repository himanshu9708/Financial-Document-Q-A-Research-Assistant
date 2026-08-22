"""
embedder.py

Turns chunk text into embeddings — numeric vectors that capture
meaning, not just words. This is what lets semantic search find a
chunk about "revenue growth" even if the user's question says
"sales increase" instead.

What an embedding actually is:
    A fixed-length list of numbers (e.g. 384 numbers for the model
    used here) that represents a piece of text's position in
    "meaning space." Two pieces of text with similar meaning end up
    with vectors that point in a similar direction, even if they don't
    share any of the same words.

Why we need it:
    BM25 (Phase 3's other retriever) matches exact words. It's great
    for "Q3 2024 revenue" but blind to a question phrased differently
    from the source text. Embeddings fix that blind spot — at the cost
    of sometimes missing an exact number or ticker that BM25 would
    have caught. That's exactly why Phase 3 combines both (hybrid
    retrieval) instead of picking one.

How "semantic similarity" is measured:
    Once two chunks of text are vectors, we measure how similar their
    meaning is with cosine similarity — the cosine of the angle
    between the two vectors. 1.0 means "point in exactly the same
    direction" (near-identical meaning), 0 means "unrelated," and
    ChromaDB (Phase 3) handles this distance calculation internally
    when we query it.

What the vector's dimensions represent:
    Not something a human can read directly — each of the 384 numbers
    is a learned feature the model uses internally. You can't say
    "dimension 12 means revenue." What matters is the *relationship*
    between vectors (how close two vectors are), not any single
    number in them.

We use a small, pretrained, general-purpose model (all-MiniLM-L6-v2)
rather than training our own — training embedding models requires
far more data and compute than a portfolio project needs, and a good
pretrained model already generalizes well to financial text.
"""

from sentence_transformers import SentenceTransformer

# A small, fast, well-regarded general-purpose embedding model.
# 384-dimensional output vectors. Good default for a portfolio project;
# swapping this for a finance-specific model is a reasonable later
# experiment, not something to assume is "obviously better" up front.
DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"

# Module-level cache so repeated calls in the same process don't reload
# the model from disk every time (loading is the slow part, not encoding).
_model_cache: dict[str, SentenceTransformer] = {}


def load_embedding_model(model_name: str = DEFAULT_MODEL_NAME) -> SentenceTransformer:
    """
    Load (and cache) a sentence-transformers embedding model.

    Args:
        model_name: Name of a sentence-transformers model on the
            Hugging Face Hub, e.g. "all-MiniLM-L6-v2". The first call
            downloads and caches it locally; later calls reuse the
            local cache automatically.

    Returns:
        A loaded SentenceTransformer model, ready for .encode().
    """
    if model_name not in _model_cache:
        _model_cache[model_name] = SentenceTransformer(model_name)
    return _model_cache[model_name]


def create_embeddings(texts: list[str], model: SentenceTransformer = None) -> list[list[float]]:
    """
    Embed a list of texts into vectors.

    Args:
        texts: List of chunk texts to embed. Should already be cleaned
            (see src/parsing/text_cleaner.py) — embedding raw,
            un-cleaned PDF text wastes model capacity on formatting
            noise instead of meaning.
        model: A pre-loaded SentenceTransformer. If None, loads the
            default model (DEFAULT_MODEL_NAME) via load_embedding_model().

    Returns:
        A list of embedding vectors (one per input text, same order),
        each a plain Python list of floats — this shape is what
        ChromaDB expects when we store them in Phase 3's vector_store.

    Raises:
        ValueError: If texts is empty.
    """
    if not texts:
        raise ValueError("create_embeddings() received an empty list of texts.")

    if model is None:
        model = load_embedding_model()

    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return embeddings.tolist()
