"""
driver_vectordb.py
------------------
ChromaDB-backed vector store for driver face embeddings.
Each driver is stored with their SQLite driver_id as the document ID,
so the vector DB always mirrors the portal database.
"""

import os
import sqlite3
import numpy as np
import chromadb


class DriverVectorDB:
    """Thin wrapper around a ChromaDB collection for driver face embeddings."""

    COLLECTION = "driver_faces"

    def __init__(self, db_path: str = "driver_vectordb"):
        os.makedirs(db_path, exist_ok=True)
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _normalize_embedding(embedding: np.ndarray) -> np.ndarray | None:
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vec.size == 0 or not np.all(np.isfinite(vec)):
            return None
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-8:
            return None
        return (vec / norm).astype(np.float32)

    # ── Write ──────────────────────────────────────────────────────────────

    def add_driver(self, driver_id: int, name: str, embedding: np.ndarray) -> None:
        """Upsert a driver embedding. Safe to call on re-enroll."""
        vec = self._normalize_embedding(embedding)
        if vec is None:
            raise ValueError(f"Invalid embedding for driver_id={driver_id}")

        vec_id = f"drv_{driver_id}"
        self.collection.upsert(
            ids=[vec_id],
            embeddings=[vec.tolist()],
            metadatas=[{"driver_id": driver_id, "name": name}],
        )

    def remove_driver(self, driver_id: int) -> None:
        """Delete a driver from the vector store (called on admin delete)."""
        vec_id = f"drv_{driver_id}"
        try:
            self.collection.delete(ids=[vec_id])
        except Exception:
            pass  # already absent — that's fine

    # ── Read ───────────────────────────────────────────────────────────────

    def identify(
        self,
        embedding: np.ndarray,
        threshold: float = 0.55,
        margin: float = 0.04,
    ) -> tuple[int | None, str, float]:
        """
        Query the vector store with a single embedding.

        Returns
        -------
        (driver_id, name, similarity)
            driver_id is None and name is "Unknown" when no match clears
            the threshold.
        """
        vec = self._normalize_embedding(embedding)
        if vec is None:
            return None, "Unknown", 0.0

        if self.collection.count() == 0:
            return None, "Unknown", 0.0

        n_results = min(2, self.collection.count())
        results = self.collection.query(
            query_embeddings=[vec.tolist()],
            n_results=n_results,
        )

        if (
            results
            and results.get("distances")
            and results["distances"]
            and results["distances"][0]
            and results.get("metadatas")
            and results["metadatas"]
            and results["metadatas"][0]
        ):
            distances = results["distances"][0]
            metadatas = results["metadatas"][0]
            distance = float(distances[0])
            similarity = max(0.0, min(1.0, 1.0 - distance))
            meta = metadatas[0]

            if len(distances) > 1:
                second_similarity = max(0.0, min(1.0, 1.0 - float(distances[1])))
                if (similarity - second_similarity) < margin:
                    return None, "Unknown", 0.0

            if similarity >= threshold:
                return int(meta["driver_id"]), meta["name"], similarity

        return None, "Unknown", 0.0

    # ── Sync ───────────────────────────────────────────────────────────────

    def sync_from_sqlite(self, sqlite_path: str) -> int:
        """
        On startup, ensure every driver in SQLite with a stored embedding
        is represented in the vector DB.  Returns number of drivers synced.
        """
        if not os.path.exists(sqlite_path):
            return 0

        conn = sqlite3.connect(sqlite_path)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT driver_id, name, face_embedding FROM drivers "
            "WHERE face_embedding IS NOT NULL AND active = 1"
        ).fetchall()
        conn.close()

        synced = 0
        for row in rows:
            try:
                emb = np.frombuffer(row["face_embedding"], dtype=np.float32)
                self.add_driver(row["driver_id"], row["name"], emb)
                synced += 1
            except Exception:
                pass

        return synced

    def count(self) -> int:
        return self.collection.count()
