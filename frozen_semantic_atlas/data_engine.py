from dataclasses import dataclass
from typing import Callable, Iterable, List, Tuple

from .log_parser import DrainLogParser, LogEvent, extract_timestamp, parse_raw_lines


@dataclass
class Window:
    start_ts: float
    end_ts: float
    events: List[LogEvent]


def chronological_split(
    raw_lines: Iterable[str],
    timestamp_extractor: Callable[[str], Tuple[float, str]] = extract_timestamp,
    train_ratio: float = 0.8,
) -> Tuple[List[str], List[str], float]:
    """Split raw logs into train/test with strict chronological ordering."""
    parsed = []
    for raw in raw_lines:
        ts, _ = timestamp_extractor(raw)
        parsed.append((ts, raw))
    parsed.sort(key=lambda item: item[0])
    if not parsed:
        return [], [], 0.0
    if len(parsed) < 2:
        return [raw for _, raw in parsed], [], parsed[-1][0]
    split_index = max(1, int(len(parsed) * train_ratio))
    split_index = min(split_index, len(parsed) - 1)
    train = [raw for _, raw in parsed[:split_index]]
    test = [raw for _, raw in parsed[split_index:]]
    split_time = parsed[split_index][0]
    return train, test, split_time


def window_events(
    events: List[LogEvent],
    delta_t: float,
    stride: float,
) -> List[Window]:
    """Create causal sliding windows over time-ordered events."""
    if not events:
        return []
    events = sorted(events, key=lambda e: e.timestamp)
    start_time = events[0].timestamp
    end_time = events[-1].timestamp
    windows: List[Window] = []
    left = 0
    right = 0
    t = start_time
    while t + delta_t <= end_time + 1e-9:
        while left < len(events) and events[left].timestamp < t:
            left += 1
        while right < len(events) and events[right].timestamp < t + delta_t:
            right += 1
        window_events_list = events[left:right]
        windows.append(Window(start_ts=t, end_ts=t + delta_t, events=window_events_list))
        t += stride
    return windows


class DataEngine:
    """Coordinates parsing, strict chronological splitting, and windowing."""

    def __init__(
        self,
        parser: DrainLogParser,
        timestamp_extractor: Callable[[str], Tuple[float, str]] = extract_timestamp,
    ) -> None:
        self.parser = parser
        self.timestamp_extractor = timestamp_extractor

    def fit_transform(
        self,
        raw_lines: Iterable[str],
        train_ratio: float = 0.8,
    ) -> Tuple[List[LogEvent], List[LogEvent], float]:
        train_lines, test_lines, split_time = chronological_split(
            raw_lines, timestamp_extractor=self.timestamp_extractor, train_ratio=train_ratio
        )
        train_events = parse_raw_lines(
            train_lines, parser=self.parser, timestamp_extractor=self.timestamp_extractor, freeze=False
        )
        test_events = parse_raw_lines(
            test_lines, parser=self.parser, timestamp_extractor=self.timestamp_extractor, freeze=True
        )
        return train_events, test_events, split_time

    def make_windows(self, events: List[LogEvent], delta_t: float, stride: float) -> List[Window]:
        return window_events(events, delta_t=delta_t, stride=stride)
