from __future__ import annotations

import csv
import os
import re
import tarfile
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from .data_engine import Window, chronological_split
from .log_parser import DrainLogParser, LogEvent, extract_timestamp, parse_raw_lines


HDFS_BLOCK_REGEX = re.compile(r"\bblk_[0-9_-]+\b", re.IGNORECASE)
BGL_TS_REGEX = re.compile(r"\d{4}-\d{2}-\d{2}-\d{2}\.\d{2}\.\d{2}\.\d+")

LOGHUB_BASES = [
    "https://zenodo.org/record/3227177/files",
    "https://zenodo.org/records/3227177/files",
]
HDFS_ARCHIVE = "HDFS_1.tar.gz?download=1"
BGL_ARCHIVE = "BGL.tar.gz?download=1"


class DataLoader:
    """Dataset-aware loader for HDFS and BGL logs.

    HDFS: session windows keyed by block_id.
    BGL: fixed/sliding windows by event count.
    """

    def __init__(
        self,
        parser: DrainLogParser,
        timestamp_extractor: Callable[[str], Tuple[float, str]] = extract_timestamp,
        block_id_regex: re.Pattern = HDFS_BLOCK_REGEX,
    ) -> None:
        self.parser = parser
        self.timestamp_extractor = timestamp_extractor
        self.block_id_regex = block_id_regex

    def load_hdfs(
        self,
        raw_lines: Iterable[str],
        train_ratio: float = 0.8,
    ) -> Tuple[List[Window], List[Window], float]:
        """Parse HDFS logs and create session windows by block_id."""
        train_lines, test_lines, split_time = chronological_split(
            raw_lines, timestamp_extractor=self.timestamp_extractor, train_ratio=train_ratio
        )
        train_events = parse_raw_lines(
            train_lines, parser=self.parser, timestamp_extractor=self.timestamp_extractor, freeze=False
        )
        test_events = parse_raw_lines(
            test_lines, parser=self.parser, timestamp_extractor=self.timestamp_extractor, freeze=True
        )
        train_windows = self._session_windows(train_events)
        test_windows = self._session_windows(test_events)
        return train_windows, test_windows, split_time

    def load_bgl(
        self,
        raw_lines: Iterable[str],
        train_ratio: float = 0.8,
        window_size: int = 100,
        stride: Optional[int] = None,
    ) -> Tuple[List[Window], List[Window], float]:
        """Parse BGL logs and create fixed/sliding windows by event count."""
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        stride = window_size if stride is None else stride
        if stride <= 0:
            raise ValueError("stride must be positive")

        train_lines, test_lines, split_time = chronological_split(
            raw_lines, timestamp_extractor=self.timestamp_extractor, train_ratio=train_ratio
        )
        train_events = parse_raw_lines(
            train_lines, parser=self.parser, timestamp_extractor=self.timestamp_extractor, freeze=False
        )
        test_events = parse_raw_lines(
            test_lines, parser=self.parser, timestamp_extractor=self.timestamp_extractor, freeze=True
        )
        train_windows = self._count_windows(train_events, window_size=window_size, stride=stride)
        test_windows = self._count_windows(test_events, window_size=window_size, stride=stride)
        return train_windows, test_windows, split_time

    def _session_windows(self, events: List[LogEvent]) -> List[Window]:
        if not events:
            return []
        sessions: defaultdict[str, List[LogEvent]] = defaultdict(list)
        for event in events:
            block_id = self._extract_block_id(event.raw) or "UNK"
            sessions[block_id].append(event)

        windows: List[Window] = []
        for session_events in sessions.values():
            session_events.sort(key=lambda e: e.timestamp)
            start_ts = session_events[0].timestamp
            end_ts = session_events[-1].timestamp
            windows.append(Window(start_ts=start_ts, end_ts=end_ts, events=session_events))
        windows.sort(key=lambda w: w.start_ts)
        return windows

    def _count_windows(self, events: List[LogEvent], window_size: int, stride: int) -> List[Window]:
        if not events:
            return []
        events = sorted(events, key=lambda e: e.timestamp)
        windows: List[Window] = []
        for start in range(0, max(1, len(events) - window_size + 1), stride):
            chunk = events[start : start + window_size]
            if len(chunk) < window_size:
                break
            windows.append(Window(start_ts=chunk[0].timestamp, end_ts=chunk[-1].timestamp, events=chunk))
        return windows

    def _extract_block_id(self, raw_line: str) -> Optional[str]:
        match = self.block_id_regex.search(raw_line)
        if match:
            return match.group(0)
        return None


class LogDataLoader:
    """Dataset-aware loader for HDFS and BGL with optional download."""

    def __init__(
        self,
        parser: DrainLogParser,
        hdfs_timestamp_extractor: Callable[[str], Tuple[float, str]] = None,
        bgl_timestamp_extractor: Callable[[str], Tuple[float, str]] = None,
        block_id_regex: re.Pattern = HDFS_BLOCK_REGEX,
    ) -> None:
        self.parser = parser
        self.block_id_regex = block_id_regex
        self.hdfs_timestamp_extractor = hdfs_timestamp_extractor or extract_hdfs_timestamp
        self.bgl_timestamp_extractor = bgl_timestamp_extractor or extract_bgl_timestamp

    def download_datasets(self, dataset_dir: str = "./datasets") -> None:
        """Download and extract HDFS and BGL datasets without parsing."""
        dataset_path = Path(dataset_dir)
        # Trigger download logic for HDFS
        self._resolve_hdfs_paths(dataset_path, download_if_missing=True)
        # Trigger download logic for BGL
        self._resolve_bgl_paths(dataset_path, download_if_missing=True)
        print(f"Datasets ensured at {dataset_path.absolute()}")

    def load_hdfs(
        self,
        dataset_dir: str = "./datasets",
        train_ratio: float = 0.8,
        download_if_missing: bool = True,
    ) -> Tuple[List[Window], List[int], List[Window], List[int], float]:
        """Load HDFS logs with session windows and block-level labels."""
        dataset_path = Path(dataset_dir)
        hdfs_log, label_csv = self._resolve_hdfs_paths(dataset_path, download_if_missing)
        raw_lines = _read_lines(hdfs_log)

        train_lines, test_lines, split_time = chronological_split(
            raw_lines, timestamp_extractor=self.hdfs_timestamp_extractor, train_ratio=train_ratio
        )
        train_events = parse_raw_lines(
            train_lines, parser=self.parser, timestamp_extractor=self.hdfs_timestamp_extractor, freeze=False
        )
        test_events = parse_raw_lines(
            test_lines, parser=self.parser, timestamp_extractor=self.hdfs_timestamp_extractor, freeze=True
        )

        labels = self._load_hdfs_labels(label_csv)
        train_windows, train_labels = self._session_windows_with_labels(train_events, labels)
        test_windows, test_labels = self._session_windows_with_labels(test_events, labels)
        return train_windows, train_labels, test_windows, test_labels, split_time

    def load_bgl(
        self,
        dataset_dir: str = "./datasets",
        train_ratio: float = 0.8,
        window_size: int = 100,
        stride: int = 20,
        download_if_missing: bool = True,
    ) -> Tuple[List[Window], List[int], List[Window], List[int], float]:
        """Load BGL logs with sliding windows and window-level labels."""
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        if stride <= 0:
            raise ValueError("stride must be positive")

        dataset_path = Path(dataset_dir)
        bgl_log = self._resolve_bgl_paths(dataset_path, download_if_missing)
        raw_lines = _read_lines(bgl_log)

        train_lines, test_lines, split_time = chronological_split(
            raw_lines, timestamp_extractor=self.bgl_timestamp_extractor, train_ratio=train_ratio
        )
        train_events = parse_raw_lines(
            train_lines, parser=self.parser, timestamp_extractor=self.bgl_timestamp_extractor, freeze=False
        )
        test_events = parse_raw_lines(
            test_lines, parser=self.parser, timestamp_extractor=self.bgl_timestamp_extractor, freeze=True
        )

        train_windows, train_labels = self._count_windows_with_labels(
            train_events, window_size=window_size, stride=stride
        )
        test_windows, test_labels = self._count_windows_with_labels(
            test_events, window_size=window_size, stride=stride
        )
        return train_windows, train_labels, test_windows, test_labels, split_time

    def _session_windows_with_labels(
        self, events: List[LogEvent], label_map: Dict[str, int]
    ) -> Tuple[List[Window], List[int]]:
        if not events:
            return [], []
        sessions: defaultdict[str, List[LogEvent]] = defaultdict(list)
        for event in events:
            block_id = self._extract_block_id(event.raw) or "UNK"
            sessions[block_id].append(event)

        windows: List[Window] = []
        labels: List[int] = []
        for block_id, session_events in sessions.items():
            session_events.sort(key=lambda e: e.timestamp)
            start_ts = session_events[0].timestamp
            end_ts = session_events[-1].timestamp
            windows.append(Window(start_ts=start_ts, end_ts=end_ts, events=session_events))
            labels.append(int(label_map.get(block_id, 0)))

        sorted_pairs = sorted(zip(windows, labels), key=lambda item: item[0].start_ts)
        windows, labels = zip(*sorted_pairs) if sorted_pairs else ([], [])
        return list(windows), list(labels)

    def _count_windows_with_labels(
        self, events: List[LogEvent], window_size: int, stride: int
    ) -> Tuple[List[Window], List[int]]:
        if not events:
            return [], []
        events = sorted(events, key=lambda e: e.timestamp)
        windows: List[Window] = []
        labels: List[int] = []
        for start in range(0, max(1, len(events) - window_size + 1), stride):
            chunk = events[start : start + window_size]
            if len(chunk) < window_size:
                break
            windows.append(Window(start_ts=chunk[0].timestamp, end_ts=chunk[-1].timestamp, events=chunk))
            labels.append(self._label_bgl_window(chunk))
        return windows, labels

    def _label_bgl_window(self, events: List[LogEvent]) -> int:
        for event in events:
            if _bgl_line_label(event.raw) != 0:
                return 1
        return 0

    def _load_hdfs_labels(self, label_csv: Path) -> Dict[str, int]:
        label_map: Dict[str, int] = {}
        with label_csv.open("r", encoding="utf-8", errors="ignore") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames:
                fields = {name.lower(): name for name in reader.fieldnames}
                block_field = fields.get("blockid") or fields.get("block_id") or list(fields.values())[0]
                label_field = fields.get("label") or list(fields.values())[1]
                for row in reader:
                    block_id = row.get(block_field, "").strip()
                    label_val = row.get(label_field, "").strip()
                    if not block_id:
                        continue
                    label_map[block_id] = _normalize_label(label_val)
            else:
                handle.seek(0)
                reader2 = csv.reader(handle)
                for row in reader2:
                    if len(row) < 2:
                        continue
                    label_map[row[0].strip()] = _normalize_label(row[1].strip())
        return label_map

    def _resolve_hdfs_paths(self, dataset_dir: Path, download_if_missing: bool) -> Tuple[Path, Path]:
        candidates = [
            dataset_dir / "HDFS" / "HDFS.log",
            dataset_dir / "HDFS.log",
            dataset_dir / "HDFS" / "anomaly_label.csv",
            dataset_dir / "anomaly_label.csv",
        ]
        if download_if_missing and not any(path.exists() for path in candidates):
            self._download_and_extract(HDFS_ARCHIVE, dataset_dir)
        hdfs_log = _find_file(dataset_dir, "HDFS.log")
        label_csv = _find_file(dataset_dir, "anomaly_label.csv")
        if hdfs_log is None or label_csv is None:
            raise FileNotFoundError("HDFS.log and anomaly_label.csv not found in dataset_dir")
        return hdfs_log, label_csv

    def _resolve_bgl_paths(self, dataset_dir: Path, download_if_missing: bool) -> Path:
        candidate = _find_file(dataset_dir, "BGL.log")
        if candidate is None and download_if_missing:
            self._download_and_extract(BGL_ARCHIVE, dataset_dir)
            candidate = _find_file(dataset_dir, "BGL.log")
        if candidate is None:
            raise FileNotFoundError("BGL.log not found in dataset_dir")
        return candidate

    def _download_and_extract(self, archive_name: str, dataset_dir: Path) -> None:
        dataset_dir.mkdir(parents=True, exist_ok=True)
        archive_path = dataset_dir / os.path.basename(archive_name.split("?")[0])
        if not archive_path.exists():
            last_err: Optional[Exception] = None
            for base in LOGHUB_BASES:
                url = f"{base}/{archive_name}"
                try:
                    urllib.request.urlretrieve(url, archive_path)
                    last_err = None
                    break
                except Exception as exc:  # pragma: no cover - network
                    last_err = exc
            if last_err is not None:
                raise last_err
        if tarfile.is_tarfile(archive_path):
            with tarfile.open(archive_path, "r:*") as tar:
                tar.extractall(path=dataset_dir)

    def _extract_block_id(self, raw_line: str) -> Optional[str]:
        match = self.block_id_regex.search(raw_line)
        return match.group(0) if match else None


def extract_hdfs_timestamp(raw_line: str) -> Tuple[float, str]:
    """Parse HDFS timestamp at line start: YYMMDD HHMMSS ..."""
    raw_line = raw_line.strip()
    match = re.match(r"^(\d{6})\s+(\d{6})\s+", raw_line)
    if not match:
        return extract_timestamp(raw_line)
    dt = datetime.strptime(match.group(1) + match.group(2), "%y%m%d%H%M%S")
    dt = dt.replace(tzinfo=timezone.utc)
    remainder = raw_line[match.end() :].lstrip(" -")
    return dt.timestamp(), remainder


def extract_bgl_timestamp(raw_line: str) -> Tuple[float, str]:
    """Parse BGL timestamp; preserves label removal if present."""
    label, line = _split_bgl_label(raw_line)
    match = BGL_TS_REGEX.search(line)
    if not match:
        return extract_timestamp(line)
    ts_text = match.group(0)
    dt = datetime.strptime(ts_text, "%Y-%m-%d-%H.%M.%S.%f")
    dt = dt.replace(tzinfo=timezone.utc)
    remainder = line[match.end() :].lstrip(" -")
    return dt.timestamp(), remainder


def _split_bgl_label(raw_line: str) -> Tuple[str, str]:
    tokens = raw_line.strip().split()
    if not tokens:
        return "-", raw_line
    label = tokens[0]
    return label, " ".join(tokens[1:])


def _bgl_line_label(raw_line: str) -> int:
    label, _ = _split_bgl_label(raw_line)
    return 0 if label == "-" else 1


def _normalize_label(value: str) -> int:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "anomaly", "abnormal", "anomalous", "yes"}:
        return 1
    if normalized in {"0", "false", "normal", "benign", "no"}:
        return 0
    try:
        return 1 if float(normalized) != 0 else 0
    except ValueError:
        return 0


def _read_lines(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        return [line.rstrip("\n") for line in handle]


def _find_file(root: Path, filename: str) -> Optional[Path]:
    for dirpath, _, filenames in os.walk(root):
        if filename in filenames:
            return Path(dirpath) / filename
    return None
