
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis


class IBVAPFaceRecognitionEngine:
    """Face enrollment and matching with multiple reference images."""

    def __init__(
        self,
        database_path="models/face_database.npz",
        similarity_threshold=0.45,
    ):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.similarity_threshold = similarity_threshold

        # Each name maps to a list of normalized embeddings.
        self.known_faces = {}

        self.app = FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"],
        )
        self.app.prepare(ctx_id=-1, det_size=(640, 640))

        self._load_database()

    def _load_database(self):
        """Load saved names, embeddings and their reference counts."""
        if not self.database_path.exists():
            return

        with np.load(self.database_path, allow_pickle=False) as data:
            names = data["names"].tolist()
            embeddings = data["embeddings"].astype(np.float32)

            if "counts" in data.files:
                counts = data["counts"].tolist()
            else:
                # Backward compatibility with the previous database.
                counts = [1] * len(names)

        offset = 0
        for name, count in zip(names, counts):
            self.known_faces[name] = [
                embedding.copy()
                for embedding in embeddings[offset:offset + count]
            ]
            offset += count

    def _save_database(self):
        """Persist all reference embeddings in one NPZ file."""
        names = []
        counts = []
        all_embeddings = []

        for name, embeddings in self.known_faces.items():
            if not embeddings:
                continue

            names.append(name)
            counts.append(len(embeddings))
            all_embeddings.extend(embeddings)

        matrix = (
            np.stack(all_embeddings).astype(np.float32)
            if all_embeddings
            else np.empty((0, 512), dtype=np.float32)
        )

        np.savez(
            self.database_path,
            names=np.asarray(names, dtype=str),
            counts=np.asarray(counts, dtype=np.int32),
            embeddings=matrix,
        )

    def _extract_embedding(self, image_path):
        """Extract a normalized embedding from the largest face."""
        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(f"Could not load image: {image_path}")

        faces = self.app.get(image)

        if not faces:
            raise ValueError("No face detected in the image.")

        if len(faces) > 1:
            print("Warning: multiple faces found; using the largest.")

        face = max(
            faces,
            key=lambda item: (
                (item.bbox[2] - item.bbox[0])
                * (item.bbox[3] - item.bbox[1])
            ),
        )

        embedding = np.asarray(face.embedding, dtype=np.float32)
        norm = np.linalg.norm(embedding)

        if norm == 0:
            raise ValueError("Invalid zero-length face embedding.")

        return embedding / norm

    def enroll(self, name, image_path):
        """Add a reference photo; replace all references for that name."""
        name = name.strip()

        if not name:
            raise ValueError("Name cannot be empty.")

        embedding = self._extract_embedding(image_path)
        self.known_faces[name] = [embedding]
        self._save_database()

        return {
            "name": name,
            "status": "enrolled",
            "reference_images": 1,
            "database_path": str(self.database_path),
        }

    def add_reference(self, name, image_path):
        """Add another reference image to an existing enrolled person."""
        name = name.strip()

        if name not in self.known_faces:
            raise ValueError(
                f"{name!r} is not enrolled. Use enroll() first."
            )

        embedding = self._extract_embedding(image_path)
        self.known_faces[name].append(embedding)
        self._save_database()

        return {
            "name": name,
            "status": "reference_added",
            "reference_images": len(self.known_faces[name]),
        }

    def recognize(self, image_path):
        """Match a face against every enrolled reference embedding."""
        query = self._extract_embedding(image_path)

        if not self.known_faces:
            return {
                "name": "Unknown",
                "similarity": None,
                "status": "no_enrolled_faces",
            }

        scores = {}

        for name, embeddings in self.known_faces.items():
            # Use the highest similarity across that person's references.
            scores[name] = max(
                float(np.dot(query, embedding))
                for embedding in embeddings
            )

        best_name = max(scores, key=scores.get)
        best_score = scores[best_name]

        if best_score < self.similarity_threshold:
            return {
                "name": "Unknown",
                "similarity": best_score,
                "status": "no_match",
            }

        return {
            "name": best_name,
            "similarity": best_score,
            "status": "matched",
        }

    def list_enrolled(self):
        """Return names and reference counts, without exposing embeddings."""
        return {
            name: len(embeddings)
            for name, embeddings in sorted(self.known_faces.items())
        }