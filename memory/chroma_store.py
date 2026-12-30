"""ChromaDB dual-collection vector store for Goal Search (Text) and State Search (Image)."""

from __future__ import annotations

from dataclasses import dataclass
import io
import logging
from pathlib import Path
from typing import Callable

import chromadb
import numpy as np
from PIL import Image

import config

logger = logging.getLogger("vsion.chroma")

TEXT_COLLECTION_NAME = "screen_text_embeddings"
IMAGE_COLLECTION_NAME = "screen_image_embeddings"


@dataclass(frozen=True)
class VectorSearchHit:
    """Single candidate match returned from ChromaDB semantic search."""

    id: str
    distance: float
    document: str
    metadata: dict


def _local_image_fingerprint(image: Image.Image, grid_size: int = 16) -> list[float]:
    """Deterministic L2-normalized RGB visual descriptor fallback (768 dims)."""
    thumb = image.convert("RGB").resize((grid_size, grid_size), Image.Resampling.BILINEAR)
    arr = np.asarray(thumb, dtype=np.float32).reshape(-1) / 255.0
    norm = float(np.linalg.norm(arr))
    if norm > 1e-8:
        arr = arr / norm
    return arr.tolist()


class GeminiEmbeddingProvider:
    """Generates text and multimodal image embeddings via google-genai (v1beta)."""

    def __init__(
        self,
        api_key: str | None = None,
        text_model: str | None = None,
        image_model: str | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else config.GEMINI_API_KEY
        self.text_model = text_model or config.GEMINI_TEXT_EMBEDDING_MODEL
        self.image_model = image_model or config.GEMINI_IMAGE_EMBEDDING_MODEL
        self._client = None

    def _get_client(self):
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is not set.")
        if self._client is None:
            from google import genai

            self._client = genai.Client(
                api_key=self.api_key,
                http_options={"api_version": "v1beta"},
            )
        return self._client

    def embed_text(self, text: str) -> list[float]:
        client = self._get_client()
        resp = client.models.embed_content(
            model=self.text_model,
            contents=text,
        )
        return list(resp.embeddings[0].values)

    def embed_image(self, image: Image.Image) -> list[float]:
        try:
            from google.genai import types

            client = self._get_client()
            # Downscale moderately for fast multimodal embedding
            copy = image.convert("RGB").copy()
            copy.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            copy.save(buf, format="JPEG", quality=85)

            resp = client.models.embed_content(
                model=self.image_model,
                contents=[types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")],
            )
            return list(resp.embeddings[0].values)
        except Exception as exc:
            logger.warning(
                "Gemini multimodal image embedding unavailable (%s); using local visual fingerprint.",
                exc,
            )
            return _local_image_fingerprint(image)


class ChromaStore:
    """Persistent ChromaDB wrapper maintaining separate text and image collections."""

    def __init__(
        self,
        persist_dir: Path | None = None,
        text_embedder: Callable[[str], list[float]] | None = None,
        image_embedder: Callable[[Image.Image], list[float]] | None = None,
    ) -> None:
        self.persist_dir = Path(persist_dir) if persist_dir is not None else config.CHROMA_DB_DIR
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self._provider = GeminiEmbeddingProvider()
        self._embed_text = text_embedder or self._provider.embed_text
        self._embed_image = image_embedder or self._provider.embed_image

        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._text_col = self._client.get_or_create_collection(
            name=TEXT_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._image_col = self._client.get_or_create_collection(
            name=IMAGE_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_screen(
        self,
        screen_id: str,
        name: str,
        description: str,
        image: Image.Image,
    ) -> None:
        """Index a trained screen in both text (Goal Search) and image (State Search) collections."""
        combined_text = f"{name}: {description}".strip(": ")
        text_vec = self._embed_text(combined_text)
        self._text_col.upsert(
            ids=[f"screen:{screen_id}"],
            embeddings=[text_vec],
            documents=[combined_text],
            metadatas=[
                {
                    "screen_id": screen_id,
                    "element_id": "",
                    "record_type": "screen",
                    "name": name,
                }
            ],
        )

        img_vec = self._embed_image(image)
        self._image_col.upsert(
            ids=[f"screen:{screen_id}"],
            embeddings=[img_vec],
            documents=[combined_text],
            metadatas=[
                {
                    "screen_id": screen_id,
                    "name": name,
                }
            ],
        )

    def upsert_ui_element(
        self,
        element_id: str,
        screen_id: str,
        description: str,
        action_type: str = "click",
    ) -> None:
        """Index an approved UI element description for Goal Search (Text)."""
        text_vec = self._embed_text(description)
        self._text_col.upsert(
            ids=[f"element:{element_id}"],
            embeddings=[text_vec],
            documents=[description],
            metadatas=[
                {
                    "screen_id": screen_id,
                    "element_id": element_id,
                    "record_type": "ui_element",
                    "action_type": action_type,
                }
            ],
        )

    def search_goals_by_text(self, query_text: str, top_k: int = 5) -> list[VectorSearchHit]:
        """Goal Search (Text): semantic search over saved screen and UI element descriptions."""
        count = self._text_col.count()
        if count == 0:
            return []
        query_vec = self._embed_text(query_text)
        res = self._text_col.query(
            query_embeddings=[query_vec],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )
        return self._unpack_hits(res)

    def search_states_by_image(self, image: Image.Image, top_k: int = 5) -> list[VectorSearchHit]:
        """State Search (Image): semantic search over saved reference screenshots."""
        count = self._image_col.count()
        if count == 0:
            return []
        img_vec = self._embed_image(image)
        res = self._image_col.query(
            query_embeddings=[img_vec],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )
        return self._unpack_hits(res)

    def delete_screen(self, screen_id: str) -> None:
        """Remove a screen and all its child UI element embeddings from both collections."""
        try:
            self._text_col.delete(where={"screen_id": screen_id})
        except Exception:
            pass
        try:
            self._image_col.delete(ids=[f"screen:{screen_id}"])
        except Exception:
            pass

    def delete_ui_element(self, element_id: str) -> None:
        """Remove a single UI element embedding from the text collection."""
        try:
            self._text_col.delete(ids=[f"element:{element_id}"])
        except Exception:
            pass

    @staticmethod
    def _unpack_hits(res: dict) -> list[VectorSearchHit]:
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        return [
            VectorSearchHit(
                id=str(hit_id),
                distance=float(dist),
                document=str(doc or ""),
                metadata=dict(meta or {}),
            )
            for hit_id, doc, meta, dist in zip(ids, docs, metas, dists)
        ]
