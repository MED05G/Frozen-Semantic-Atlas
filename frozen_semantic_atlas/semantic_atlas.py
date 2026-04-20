"""Frozen Semantic Atlas for Log-to-Image Transformation.

This module implements the **Frozen Semantic Atlas** - a key novel contribution
that maps log templates to fixed 2D spatial coordinates. Unlike dynamic approaches,
the atlas is "frozen" after training, ensuring:

1. **Spatial Consistency**: Same template always maps to same location
2. **Semantic Clustering**: Semantically similar templates cluster together
3. **Deterministic Grids**: Reproducible image generation for any log sequence

Architecture:
-----------
    Templates → Embeddings → PCA(2D) → Grid Coordinates
                   ↓
         [TF-IDF or Word2Vec]
    
    Grid Layout:
    ┌────────────────────────┐
    │ UNK Ring (border)      │  ← Unknown/OOV templates
    │  ┌──────────────────┐  │
    │  │                  │  │
    │  │  Known Templates │  │  ← Fitted templates
    │  │  (inner region)  │  │
    │  │                  │  │
    │  └──────────────────┘  │
    └────────────────────────┘

The UNK ring places out-of-vocabulary templates on the border,
visually distinguishing them from known patterns.

Example:
-------
    >>> config = AtlasConfig(grid_size=64, embedding_model="tfidf")
    >>> atlas = SemanticAtlas(config)
    >>> 
    >>> # Fit on training templates
    >>> templates = {"E1": "Connection <*> established", "E2": "Error <*> failed"}
    >>> atlas.fit(templates)
    >>> 
    >>> # Get coordinates for templates
    >>> x, y = atlas.get_coord("E1")  # Known template
    >>> x, y = atlas.transform("Connection timeout")  # New template
"""

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple
import json
import pickle
from pathlib import Path

import numpy as np


@dataclass
class AtlasConfig:
    """Configuration for the Semantic Atlas.
    
    Attributes:
        grid_size: Size of the output grid (grid_size × grid_size).
            Larger grids provide more spatial resolution but increase
            computational cost. Default: 64.
        unk_ring_thickness: Width of the border ring for unknown templates.
            Unknown/OOV templates are hashed to positions in this border
            region, visually separating them from known templates. Default: 4.
        embed_dim: Dimensionality of embeddings (for Word2Vec only).
            TF-IDF uses vocabulary-sized sparse vectors. Default: 64.
        embedding_model: Embedding method to use.
            - "tfidf": Term Frequency-Inverse Document Frequency (sparse)
            - "word2vec": Word2Vec with mean pooling (dense)
            Default: "tfidf" (faster, works well for log templates).
        random_state: Random seed for reproducibility. Affects PCA and
            Word2Vec initialization. Default: 42.
    
    Example:
        >>> config = AtlasConfig(
        ...     grid_size=128,
        ...     embedding_model="word2vec",
        ...     embed_dim=100
        ... )
    """
    grid_size: int = 64
    unk_ring_thickness: int = 4
    embed_dim: int = 64
    embedding_model: str = "tfidf"
    random_state: int = 42
    unk_mode: str = "hash"  # "hash" or "project"
    
    def __post_init__(self) -> None:
        """Validate configuration parameters."""
        if self.grid_size < 8:
            raise ValueError(f"grid_size must be >= 8, got {self.grid_size}")
        if self.unk_ring_thickness < 1:
            raise ValueError(f"unk_ring_thickness must be >= 1, got {self.unk_ring_thickness}")
        if self.unk_ring_thickness >= self.grid_size // 2:
            raise ValueError(
                f"unk_ring_thickness ({self.unk_ring_thickness}) must be < grid_size/2 ({self.grid_size // 2})"
            )
        if self.embed_dim < 2:
            raise ValueError(f"embed_dim must be >= 2, got {self.embed_dim}")
        if self.embedding_model.lower() not in ("tfidf", "word2vec"):
            raise ValueError(f"embedding_model must be 'tfidf' or 'word2vec', got '{self.embedding_model}'")
        if self.unk_mode not in ("hash", "project"):
            raise ValueError(f"unk_mode must be 'hash' or 'project', got '{self.unk_mode}'")


class SemanticAtlas:
    """Frozen Semantic Atlas mapping templates to 2D grid coordinates.
    
    The atlas learns a mapping from log templates to spatial coordinates
    during training, then remains frozen. This ensures consistent
    spatial representation across different log sequences.
    
    Key Properties:
        - **Frozen**: Once fit(), coordinates never change
        - **Deterministic**: Same template → same coordinates
        - **Semantic**: Similar templates cluster spatially
        - **OOV Handling**: Unknown templates go to border ring
    
    Attributes:
        config: Atlas configuration parameters
        template_coords: Mapping from template_id to (x, y) grid coords
        template_coords_float: Mapping to raw PCA coordinates (pre-scaling)
        template_text_coords: Mapping from template text to (x, y) coords
        
    Example:
        >>> atlas = SemanticAtlas(AtlasConfig())
        >>> atlas.fit({"E1": "User <*> login", "E2": "User <*> logout"})
        >>> atlas.get_coord("E1")
        (32, 45)
    """

    def __init__(self, config: AtlasConfig) -> None:
        """Initialize the Semantic Atlas.
        
        Args:
            config: Configuration specifying grid size, embedding model, etc.
        """
        self.config = config
        self.template_coords: Dict[str, Tuple[int, int]] = {}
        self.template_coords_float: Dict[str, Tuple[float, float]] = {}
        self.template_text_coords: Dict[str, Tuple[int, int]] = {}
        self._coord_min: np.ndarray = np.zeros(2, dtype=np.float32)
        self._coord_max: np.ndarray = np.ones(2, dtype=np.float32)
        self._vectorizer = None
        self._w2v_model = None
        self._pca = None
        self._frozen = False
        self._n_templates: int = 0

    def fit(self, template_id_to_text: Dict[str, str]) -> "SemanticAtlas":
        """Fit the atlas on training templates and freeze coordinates.
        
        This method:
        1. Converts templates to embeddings (TF-IDF or Word2Vec)
        2. Projects embeddings to 2D via PCA
        3. Scales coordinates to grid positions
        4. Freezes the atlas (no further fitting allowed)
        
        Args:
            template_id_to_text: Mapping from template IDs (e.g., "E1", "E2")
                to template text (e.g., "Connection <*> established").
                
        Returns:
            self (for method chaining)
            
        Raises:
            RuntimeError: If atlas is already frozen
            
        Example:
            >>> atlas.fit({
            ...     "E1": "Connection <*> established",
            ...     "E2": "Error code <*>",
            ...     "E3": "Disconnected from <*>"
            ... })
        """
        if self._frozen:
            raise RuntimeError("Atlas is already frozen. Create a new instance to refit.")
            
        if not template_id_to_text:
            return self
            
        templates = list(template_id_to_text.items())
        texts = [text for _, text in templates]
        self._n_templates = len(templates)
        
        # Step 1: Embed templates
        embeddings = self._fit_embeddings(texts)
        
        # Step 2: Project to 2D
        coords_2d = self._fit_project(embeddings)
        
        # Step 3: Record coordinate ranges for scaling
        self._coord_min = coords_2d.min(axis=0)
        self._coord_max = coords_2d.max(axis=0)
        
        # Step 4: Build grid coordinate mappings
        self._build_grid_coords(templates, coords_2d)
        
        # Step 5: Freeze the atlas
        self._frozen = True
        
        return self

    def _fit_embeddings(self, texts: List[str]) -> np.ndarray:
        """Fit embedding model and transform texts to vectors.
        
        For TF-IDF: Creates sparse term-frequency vectors
        For Word2Vec: Trains on templates, uses mean pooling
        
        Args:
            texts: List of template strings to embed
            
        Returns:
            Embedding matrix of shape (n_templates, embed_dim)
        """
        model_type = self.config.embedding_model.lower()
        
        if model_type == "word2vec":
            try:
                from gensim.models import Word2Vec
            except ImportError as exc:
                raise ImportError(
                    "gensim is required for Word2Vec embeddings. "
                    "Install with: pip install gensim"
                ) from exc
                
            sentences = [text.split() for text in texts]
            self._w2v_model = Word2Vec(
                sentences=sentences,
                vector_size=self.config.embed_dim,
                window=5,
                min_count=1,
                workers=1,
                sg=1,  # Skip-gram (better for small datasets)
                seed=self.config.random_state,
            )
            return self._embed_word2vec(texts)
        
        # Default: TF-IDF
        from sklearn.feature_extraction.text import TfidfVectorizer
        
        self._vectorizer = TfidfVectorizer()
        return self._vectorizer.fit_transform(texts).toarray().astype(np.float32)

    def _fit_project(self, embeddings: np.ndarray) -> np.ndarray:
        """Fit PCA and project embeddings to 2D.
        
        PCA reduces high-dimensional embeddings to 2D coordinates
        while preserving maximum variance (semantic structure).
        
        Args:
            embeddings: High-dimensional embedding matrix
            
        Returns:
            2D coordinates array of shape (n_templates, 2)
        """
        from sklearn.decomposition import PCA
        
        n_components = min(2, embeddings.shape[1], embeddings.shape[0])
        self._pca = PCA(n_components=n_components, random_state=self.config.random_state)
        coords = self._pca.fit_transform(embeddings)
        
        # Ensure 2D output even if only 1 component
        if coords.shape[1] == 1:
            coords = np.hstack([coords, np.zeros((coords.shape[0], 1))])
            
        return coords

    def _transform_project(self, embeddings: np.ndarray) -> np.ndarray:
        """Project new embeddings using fitted PCA.
        
        Args:
            embeddings: Embedding matrix for new templates
            
        Returns:
            2D coordinates array
            
        Raises:
            RuntimeError: If PCA is not fitted
        """
        if self._pca is None:
            raise RuntimeError("PCA model is not fitted. Call fit() first.")
        return self._pca.transform(embeddings)

    def _embed_word2vec(self, texts: List[str]) -> np.ndarray:
        """Embed texts using trained Word2Vec model with mean pooling.
        
        For each text, averages the vectors of all known tokens.
        Unknown tokens are skipped. Texts with no known tokens
        get a zero vector.
        
        Args:
            texts: List of template strings
            
        Returns:
            Embedding matrix of shape (n_texts, embed_dim)
            
        Raises:
            RuntimeError: If Word2Vec model is not fitted
        """
        if self._w2v_model is None:
            raise RuntimeError("Word2Vec model is not fitted")
            
        embeddings = []
        for text in texts:
            tokens = text.split()
            vectors = [
                self._w2v_model.wv[token] 
                for token in tokens 
                if token in self._w2v_model.wv
            ]
            if vectors:
                embeddings.append(np.mean(vectors, axis=0))
            else:
                # Zero vector for texts with no known tokens
                embeddings.append(np.zeros(self.config.embed_dim, dtype=np.float32))
                
        return np.vstack(embeddings).astype(np.float32)

    def _build_grid_coords(
        self, 
        templates: List[Tuple[str, str]], 
        coords_2d: np.ndarray
    ) -> None:
        """Build mappings from template IDs/text to grid coordinates.
        
        Stores both integer grid coordinates (for rasterization) and
        float PCA coordinates (for analysis/visualization).
        
        Args:
            templates: List of (template_id, template_text) tuples
            coords_2d: PCA coordinates array of shape (n_templates, 2)
        """
        for (template_id, text), coord in zip(templates, coords_2d):
            x, y = self._scale_to_grid(coord)
            self.template_coords[template_id] = (x, y)
            self.template_text_coords[text] = (x, y)
            self.template_coords_float[template_id] = (float(coord[0]), float(coord[1]))

    def _scale_to_grid(self, coord_2d: np.ndarray) -> Tuple[int, int]:
        """Scale continuous PCA coordinates to discrete grid positions.
        
        Maps from PCA space to [pad, grid_size - 1 - pad] range,
        leaving the outer ring for unknown templates.
        
        Args:
            coord_2d: Raw 2D PCA coordinates
            
        Returns:
            (x, y) integer grid coordinates
            
        Note:
            The scaling formula ensures known templates stay in the
            inner region: [unk_ring_thickness, grid_size - 1 - unk_ring_thickness]
        """
        grid_size = self.config.grid_size
        pad = self.config.unk_ring_thickness
        
        # Usable range (excluding border)
        span = max(1, grid_size - 1 - 2 * pad)
        
        # Normalize to [0, 1]
        coord_range = np.maximum(self._coord_max - self._coord_min, 1e-6)
        scaled = (coord_2d - self._coord_min) / coord_range
        
        # Scale to inner region
        scaled = scaled * span + pad
        
        x = int(np.clip(round(float(scaled[0])), pad, grid_size - 1 - pad))
        y = int(np.clip(round(float(scaled[1])), pad, grid_size - 1 - pad))
        
        return x, y

    def _unk_coord(self, template_id: str) -> Tuple[int, int]:
        """Compute border ring coordinates for unknown templates.
        
        Unknown (OOV) templates are placed in the border ring using
        a deterministic hash-based assignment. This ensures:
        - Same unknown template always gets same coordinates
        - Unknown templates are visually distinct (on border)
        - Uniform distribution around the ring
        
        Args:
            template_id: Template ID or text to hash
            
        Returns:
            (x, y) grid coordinates on the border ring
            
        Note:
            The ring has 4 sides, and templates are distributed
            using hash modulo to select side and position.
        """
        grid_size = self.config.grid_size
        pad = max(1, self.config.unk_ring_thickness)
        inner = max(1, grid_size - 2 * pad)
        
        # Deterministic hash-based assignment
        h = abs(hash(template_id))
        side = h % 4  # Which side of the border
        pos = (h // 4) % inner  # Position along the side
        band = (h // (4 * inner)) % pad  # Which band in the ring
        
        # Map to coordinates based on side
        if side == 0:  # Top
            return pad + pos, band
        if side == 1:  # Right
            return grid_size - 1 - band, pad + pos
        if side == 2:  # Bottom
            return pad + pos, grid_size - 1 - band
        # side == 3: Left
        return band, pad + pos

    def _unk_coord_projected(self, coord_2d: np.ndarray, band: int = 0) -> Tuple[int, int]:
        """Project out-of-range coordinates onto the border ring."""
        grid_size = self.config.grid_size
        pad = max(1, self.config.unk_ring_thickness)
        denom = (self._coord_max - self._coord_min + 1e-8)
        norm = (coord_2d - self._coord_min) / denom
        x_norm, y_norm = float(norm[0]), float(norm[1])
        x = int(round(min(max(x_norm, 0.0), 1.0) * (grid_size - 1)))
        y = int(round(min(max(y_norm, 0.0), 1.0) * (grid_size - 1)))
        inner_min = pad
        inner_max = grid_size - pad - 1
        if inner_min <= x <= inner_max and inner_min <= y <= inner_max:
            dx = min(x - inner_min, inner_max - x)
            dy = min(y - inner_min, inner_max - y)
            if dx < dy:
                x = inner_min - 1 if x < grid_size / 2 else inner_max + 1
            else:
                y = inner_min - 1 if y < grid_size / 2 else inner_max + 1
        if x < pad:
            x = band
        elif x > grid_size - pad - 1:
            x = grid_size - 1 - band
        if y < pad:
            y = band
        elif y > grid_size - pad - 1:
            y = grid_size - 1 - band
        return int(x), int(y)

    def transform(self, template: str) -> Tuple[int, int]:
        """Transform a template text to grid coordinates.
        
        For known templates (seen during fit), returns stored coordinates.
        For new templates, embeds and projects them, placing OOV templates
        in the border ring.
        
        Args:
            template: Template text (not ID)
            
        Returns:
            (x, y) integer grid coordinates
            
        Raises:
            RuntimeError: If atlas is not fitted
            
        Example:
            >>> atlas.transform("User <*> login successful")
            (35, 42)
        """
        # Check if already known
        if template in self.template_text_coords:
            return self.template_text_coords[template]
            
        if not self._frozen:
            raise RuntimeError("SemanticAtlas is not fitted. Call fit() first.")
            
        # Embed and project new template
        embedding = self._transform_embedding(template)
        coord_2d = self._transform_project(embedding)[0]
        
        # Check if within trained coordinate range
        if self._is_out_of_range(coord_2d):
            if self.config.unk_mode == "project":
                return self._unk_coord_projected(coord_2d)
            return self._unk_coord(template)
            
        return self._scale_to_grid(coord_2d)

    def _transform_embedding(self, template: str) -> np.ndarray:
        """Embed a single template using fitted model.
        
        Args:
            template: Template text to embed
            
        Returns:
            Embedding vector of shape (1, embed_dim)
            
        Raises:
            RuntimeError: If embedding model is not fitted
        """
        model_type = self.config.embedding_model.lower()
        
        if model_type == "word2vec":
            return self._embed_word2vec([template])
            
        if self._vectorizer is None:
            raise RuntimeError("TF-IDF vectorizer is not fitted")
            
        return self._vectorizer.transform([template]).toarray().astype(np.float32)

    def _is_out_of_range(self, coord_2d: np.ndarray) -> bool:
        """Check if 2D coordinates are outside the training range.
        
        Templates that project outside the training distribution
        are treated as OOV and placed in the border ring.
        
        Args:
            coord_2d: PCA coordinates to check
            
        Returns:
            True if coordinates are outside [_coord_min, _coord_max]
        """
        return bool(
            np.any(coord_2d < self._coord_min) or 
            np.any(coord_2d > self._coord_max)
        )

    def get_coord(self, template_id: str) -> Tuple[int, int]:
        """Get grid coordinates for a template by its ID.
        
        For known template IDs (from fit()), returns stored coordinates.
        For unknown IDs, returns border ring coordinates via hashing.
        
        Args:
            template_id: Template identifier (e.g., "E1", "E42")
            
        Returns:
            (x, y) integer grid coordinates
            
        Example:
            >>> atlas.get_coord("E1")
            (32, 45)
            >>> atlas.get_coord("UNKNOWN_E99")  # Goes to border ring
            (3, 15)
        """
        if template_id in self.template_coords:
            return self.template_coords[template_id]
        return self._unk_coord(template_id)

    def bulk_coords(self, template_ids: Iterable[str]) -> List[Tuple[int, int]]:
        """Get coordinates for multiple template IDs efficiently.
        
        Args:
            template_ids: Iterable of template identifiers
            
        Returns:
            List of (x, y) coordinate tuples in same order
            
        Example:
            >>> atlas.bulk_coords(["E1", "E2", "E3"])
            [(32, 45), (28, 41), (35, 48)]
        """
        return [self.get_coord(template_id) for template_id in template_ids]

    def _find_nearest_free(self, start: Tuple[int, int], used: set) -> Tuple[int, int]:
        grid_size = self.config.grid_size
        pad = max(1, self.config.unk_ring_thickness)
        inner_min = pad
        inner_max = grid_size - pad - 1
        sx, sy = start
        if (sx, sy) not in used and inner_min <= sx <= inner_max and inner_min <= sy <= inner_max:
            return start
        max_r = max(grid_size, grid_size)
        for r in range(1, max_r):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    if abs(dx) != r and abs(dy) != r:
                        continue
                    x = sx + dx
                    y = sy + dy
                    if inner_min <= x <= inner_max and inner_min <= y <= inner_max and (x, y) not in used:
                        return (x, y)
        return start

    def update(self, template_id_to_text: Dict[str, str]) -> "SemanticAtlas":
        """Add new templates without refitting existing atlas (semi-adaptive update)."""
        if not self._frozen:
            raise RuntimeError("SemanticAtlas must be fitted before update().")
        if not template_id_to_text:
            return self
        used = set(self.template_coords.values())
        for template_id, text in template_id_to_text.items():
            if template_id in self.template_coords or text in self.template_text_coords:
                continue
            embedding = self._transform_embedding(text)
            coord_2d = self._transform_project(embedding)[0]
            if self._is_out_of_range(coord_2d):
                if self.config.unk_mode == "project":
                    coord = self._unk_coord_projected(coord_2d)
                else:
                    coord = self._unk_coord(template_id)
            else:
                coord = self._scale_to_grid(coord_2d)
                if coord in used:
                    coord = self._find_nearest_free(coord, used)
            self.template_coords[template_id] = coord
            self.template_text_coords[text] = coord
            used.add(coord)
            self._n_templates += 1
        return self
    
    # =========================================================================
    # State Persistence
    # =========================================================================
    
    def save(self, path: str) -> None:
        """Save the fitted atlas to disk.
        
        Saves all state needed to restore the atlas, including:
        - Configuration
        - Template coordinate mappings
        - Fitted models (vectorizer, PCA, Word2Vec)
        
        Args:
            path: File path to save to (typically .pkl extension)
            
        Raises:
            RuntimeError: If atlas is not fitted
            
        Example:
            >>> atlas.save("models/semantic_atlas.pkl")
        """
        if not self._frozen:
            raise RuntimeError("Cannot save unfitted atlas")
            
        state = {
            "config": self.config,
            "template_coords": self.template_coords,
            "template_coords_float": self.template_coords_float,
            "template_text_coords": self.template_text_coords,
            "coord_min": self._coord_min,
            "coord_max": self._coord_max,
            "vectorizer": self._vectorizer,
            "pca": self._pca,
            "w2v_model": self._w2v_model,
            "n_templates": self._n_templates,
        }
        
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(state, f)
    
    @classmethod
    def load(cls, path: str) -> "SemanticAtlas":
        """Load a saved atlas from disk.
        
        Args:
            path: Path to saved atlas file
            
        Returns:
            Restored SemanticAtlas instance
            
        Example:
            >>> atlas = SemanticAtlas.load("models/semantic_atlas.pkl")
        """
        with open(path, "rb") as f:
            state = pickle.load(f)
        
        atlas = cls(state["config"])
        atlas.template_coords = state["template_coords"]
        atlas.template_coords_float = state["template_coords_float"]
        atlas.template_text_coords = state["template_text_coords"]
        atlas._coord_min = state["coord_min"]
        atlas._coord_max = state["coord_max"]
        atlas._vectorizer = state["vectorizer"]
        atlas._pca = state["pca"]
        atlas._w2v_model = state.get("w2v_model")
        atlas._n_templates = state.get("n_templates", len(atlas.template_coords))
        atlas._frozen = True
        
        return atlas
    
    # =========================================================================
    # Analysis & Statistics
    # =========================================================================
    
    def get_stats(self) -> Dict:
        """Get atlas statistics for analysis and reporting.
        
        Returns:
            Dictionary containing:
            - n_templates: Number of fitted templates
            - grid_size: Grid dimensions
            - embedding_model: Model type used
            - pca_variance_ratio: Variance explained by each component
            - coord_bounds: Min/max PCA coordinates
            - grid_coverage: Fraction of grid cells occupied
            
        Example:
            >>> stats = atlas.get_stats()
            >>> print(f"Templates: {stats['n_templates']}")
            >>> print(f"Variance explained: {sum(stats['pca_variance_ratio']):.2%}")
        """
        stats = {
            "n_templates": self._n_templates,
            "grid_size": self.config.grid_size,
            "unk_ring_thickness": self.config.unk_ring_thickness,
            "embedding_model": self.config.embedding_model,
            "is_frozen": self._frozen,
        }
        
        if self._pca is not None:
            stats["pca_variance_ratio"] = self._pca.explained_variance_ratio_.tolist()
            stats["pca_variance_total"] = float(sum(self._pca.explained_variance_ratio_))
        
        if self._frozen:
            stats["coord_bounds"] = {
                "min": self._coord_min.tolist(),
                "max": self._coord_max.tolist(),
            }
            
            # Grid coverage analysis
            occupied = set(self.template_coords.values())
            inner_size = self.config.grid_size - 2 * self.config.unk_ring_thickness
            inner_cells = inner_size ** 2
            stats["grid_coverage"] = len(occupied) / max(1, inner_cells)
            stats["unique_positions"] = len(occupied)
            
        return stats
    
    def compute_spatial_entropy(self) -> float:
        """Compute spatial entropy of template distribution on the grid.
        
        Higher entropy indicates more uniform distribution of templates.
        Lower entropy indicates clustering (templates concentrated in few cells).
        
        This metric is useful for analyzing how well the atlas utilizes
        the available grid space.
        
        Returns:
            Normalized spatial entropy in [0, 1] range.
            1.0 = perfectly uniform distribution
            0.0 = all templates in one cell
            
        Example:
            >>> entropy = atlas.compute_spatial_entropy()
            >>> print(f"Spatial entropy: {entropy:.3f}")
        """
        if not self.template_coords:
            return 0.0
            
        # Count templates per cell
        from collections import Counter
        cell_counts = Counter(self.template_coords.values())
        
        total = sum(cell_counts.values())
        if total == 0:
            return 0.0
            
        # Compute entropy
        entropy = 0.0
        for count in cell_counts.values():
            p = count / total
            if p > 0:
                entropy -= p * np.log2(p)
        
        # Normalize by max possible entropy
        max_entropy = np.log2(max(1, len(cell_counts)))
        
        return float(entropy / max_entropy) if max_entropy > 0 else 0.0
