"""Per-topic persistence: data/<topicId>/{chunks.json, vectors.npy, images.json, image_vectors.npy}"""

import json
import os

import numpy as np

from . import config as C

_cache: dict[str, tuple[list[dict], np.ndarray]] = {}
_img_cache: dict[str, tuple[list[dict], np.ndarray]] = {}


def tdir(topic_id: str) -> str:
    """Validate topic_id to prevent path traversal (e.g., ../../etc) and return its folder."""
    if not topic_id or not topic_id.isalnum():
        raise ValueError("bad topicId")
    return os.path.join(C.DATA_DIR, topic_id)


def images_dir(topic_id: str) -> str:
    """Return per-topic extracted images directory path."""
    return os.path.join(tdir(topic_id), "images")


def save(topic_id: str, chunks: list[dict], vectors: np.ndarray) -> None:
    d = tdir(topic_id)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    np.save(os.path.join(d, "vectors.npy"), vectors)
    _cache[topic_id] = (chunks, vectors)


def load(topic_id: str) -> tuple[list[dict], np.ndarray] | None:
    d = tdir(topic_id)
    if topic_id in _cache:
        return _cache[topic_id]
    chunks_path = os.path.join(d, "chunks.json")
    vectors_path = os.path.join(d, "vectors.npy")
    if not (os.path.exists(chunks_path) and os.path.exists(vectors_path)):
        return None
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    vectors = np.load(vectors_path)
    obj = (chunks, vectors)
    _cache[topic_id] = obj
    return obj


def save_images(topic_id: str, items: list[dict], vectors: np.ndarray) -> None:
    d = tdir(topic_id)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "images.json"), "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)
    np.save(os.path.join(d, "image_vectors.npy"), vectors)
    _img_cache[topic_id] = (items, vectors)


def load_images(topic_id: str) -> tuple[list[dict], np.ndarray] | None:
    d = tdir(topic_id)
    if topic_id in _img_cache:
        return _img_cache[topic_id]
    meta_path = os.path.join(d, "images.json")
    vec_path = os.path.join(d, "image_vectors.npy")
    if not (os.path.exists(meta_path) and os.path.exists(vec_path)):
        return None
    with open(meta_path, "r", encoding="utf-8") as f:
        items = json.load(f)
    vectors = np.load(vec_path)
    obj = (items, vectors)
    _img_cache[topic_id] = obj
    return obj


def clear_cache() -> None:
    _cache.clear()
    _img_cache.clear()
