"""Session-local caching of a persisted ContextGraph's file revision."""

from __future__ import annotations

import hashlib
import os
import stat
import time
from pathlib import Path
from typing import Any, NamedTuple, Optional

# A revision recorded within one filesystem timestamp tick of the file's
# mtime cannot be trusted on stat alone: a replacement written since the
# recording can share the recorded stat tuple (same inode reused after a
# delete, same size, same tick). Two seconds covers the coarsest timestamp
# granularity on filesystems this runs on (FAT, 2 s); finer filesystems
# only make the window conservative. See _is_racy_revision.
_RACY_REVISION_WINDOW_NS = 2_000_000_000


class _FileRevision(NamedTuple):
    device: int
    inode: int
    size: int
    modified_ns: int
    changed_ns: int


class _PersistedGraphCache:
    """Publish a replacement graph only after a complete, stable native load.

    File metadata detects native atomic replacements without reading or
    hashing the whole graph on every query. It is not a multi-writer lock or
    an admission policy for externally restored historical files. When a
    revision was recorded within one timestamp tick of the file's mtime,
    the stat alone cannot prove the content is unchanged, so the content
    hash stored with the revision is checked instead (the "racy" case).
    """

    def __init__(self) -> None:
        self.graph: Optional[Any] = None
        self.path: Optional[str] = None
        self.revision: Optional[_FileRevision] = None
        self._digest: Optional[str] = None
        self._recorded_at_ns: Optional[int] = None
        self._reload_required = False

    @staticmethod
    def _revision(path: str) -> Optional[_FileRevision]:
        try:
            source = os.stat(path)
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(source.st_mode):
            raise OSError("The configured graph source is not a regular file.")
        return _FileRevision(
            source.st_dev,
            source.st_ino,
            source.st_size,
            source.st_mtime_ns,
            source.st_ctime_ns,
        )

    @staticmethod
    def _digest_of(path: str) -> Optional[str]:
        """SHA-256 of the file bytes, or None when it cannot be read."""
        try:
            return hashlib.sha256(Path(path).read_bytes()).hexdigest()
        except OSError:
            return None

    def _is_racy_revision(self) -> bool:
        """True when the recorded mtime is within one timestamp tick of
        the moment the revision was recorded, so a replacement written
        since then could share the recorded stat tuple."""
        if self.revision is None or self._recorded_at_ns is None:
            return False
        return (
            self._recorded_at_ns - self.revision.modified_ns
            < _RACY_REVISION_WINDOW_NS
        )

    def _matches_recorded_revision(
        self, path: str, revision: Optional[_FileRevision]
    ) -> bool:
        """True when the file at path still holds the recorded revision.

        A stat match is trusted except for a racy revision with a known
        content digest: then the file is hashed and the digest must match.
        A revision with no digest (recorded by an own save, which must not
        re-read the file) is trusted on the stat alone until the next load
        records a digest.
        """
        if self.revision is None and revision is None:
            return True
        if self.revision is None or revision is None or revision != self.revision:
            return False
        if self._digest is None or not self._is_racy_revision():
            return True
        digest = self._digest_of(path)
        return digest is not None and digest == self._digest

    def get_graph(self, graph: Optional[Any], path: str) -> Any:
        """Return the cached graph or load its changed configured source."""
        if graph is not self.graph:
            # Preserve the entry points' explicit reset/injected-graph behavior.
            self.graph = graph
            self.path = None
            self.revision = None
            self._digest = None
            self._recorded_at_ns = None
            self._reload_required = False

        revision = self._revision(path) if path else None
        if (
            graph is not None
            and self.path == path
            and self._matches_recorded_revision(path, revision)
            and not self._reload_required
        ):
            return graph
        if graph is not None and self.path is None and not path:
            self.path = path
            return graph

        populated = (
            self.path == path and self.revision is not None and self.revision.size > 0
        )
        if path and populated and (revision is None or revision.size == 0):
            raise ValueError(
                "A populated graph source is missing or empty; "
                "repair it before retrying."
            )

        from .context_graph import ContextGraph

        candidate = ContextGraph(advanced_analytics=True)
        digest = None
        if path:
            if revision is not None and revision.size > 0:
                # Hash the bytes about to be loaded: on a filesystem whose
                # timestamp tick is coarse, a replacement written since the
                # revision was recorded can share the recorded stat tuple,
                # so this digest is the baseline the racy check compares
                # against. Hashing before the load keeps the digest tied to
                # the loaded content even if the file changes mid-load.
                digest = self._digest_of(path)
                candidate.load_from_file(path)
            if self._revision(path) != revision:
                raise ValueError(
                    "The graph source changed while loading; retry after it is stable."
                )

        self.graph = candidate
        self.path = path
        self.revision = revision
        self._digest = digest
        self._recorded_at_ns = time.time_ns()
        self._reload_required = False
        return candidate

    def save_graph(self, graph: Any, path: str) -> None:
        """Refuse a newer source and reload from disk after any save failure."""
        try:
            if (
                graph is not self.graph
                or path != self.path
                or self._reload_required
                or self._revision(path) != self.revision
            ):
                raise ValueError(
                    "The graph source changed before saving; retry after reloading it."
                )
            graph.save_to_file(path)
            self.revision = self._revision(path)
            # No content digest here: a successful save must not re-read
            # the file, so a revision recorded by a save has no baseline
            # and the stat is trusted until the next load records one.
            self._digest = None
            self._recorded_at_ns = time.time_ns()
        except Exception:
            self._reload_required = True
            raise
