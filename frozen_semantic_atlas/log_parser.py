"""Drain-based log parser for converting unstructured logs to structured templates.

This module implements a simplified version of the Drain algorithm for log parsing,
using a fixed-depth prefix tree for efficient template matching.

The Drain algorithm provides:
- O(1) average time complexity for parsing (fixed-depth tree traversal)
- Online learning of log templates
- Automatic parameter extraction (numbers, IPs, hex values → <*>)

Reference: He et al., "Drain: An Online Log Parsing Approach with Fixed Depth Tree" (2017)

Example:
    >>> parser = DrainLogParser()
    >>> template_id, template = parser.parse_message("Block 123 received from 10.0.0.1")
    >>> print(template)
    Block <*> received from <*>
"""

import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Dict, Iterable, List, Optional, Tuple


# Regex to identify parameters (numbers, IPs, hex values) - will be replaced with <*>
DEFAULT_PARAM_REGEX = re.compile(
    r"(\b\d+\b|\b0x[0-9a-fA-F]+\b|\b\d+\.\d+\b|"
    r"\b(?:\d{1,3}\.){3}\d{1,3}\b)"
)

# Patterns to extract timestamps from log lines
DEFAULT_TS_PATTERNS = [
    # ISO format: 2024-01-15T10:30:00Z or 2024-01-15 10:30:00+00:00
    re.compile(
        r"^(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?"
        r"(?:Z|[+-]\d{2}:\d{2})?)"
    ),
    # Unix timestamp: 1705312200 or 1705312200.123
    re.compile(r"^(\d{10}(?:\.\d+)?)"),
]

# Wildcard token used to represent variable parameters
WILDCARD = "<*>"


@dataclass
class LogEvent:
    """Represents a parsed log event.
    
    This is the output format for each parsed log line, containing both
    the extracted template information and the original raw data.
    
    Attributes:
        timestamp: Unix timestamp in seconds (float for sub-second precision)
        template_id: Unique identifier for the template (e.g., "T00001")
        template: The template text with parameters replaced by <*>
        raw: Original raw log line (preserved for debugging/analysis)
    
    Example:
        >>> event = LogEvent(
        ...     timestamp=1234567890.0,
        ...     template_id="T00001",
        ...     template="Block <*> received from <*>",
        ...     raw="Block 123 received from 10.0.0.1"
        ... )
    """
    timestamp: float
    template_id: str
    template: str
    raw: str


@dataclass
class DrainCluster:
    """Represents a log template cluster in the Drain algorithm.
    
    Each cluster corresponds to a unique log template discovered during parsing.
    The template evolves as new matching logs are processed, becoming more
    general by replacing differing tokens with wildcards.
    
    Attributes:
        template_tokens: List of tokens forming the template (e.g., ["Block", "<*>", "received"])
        template_id: Unique identifier for this cluster (e.g., "T00001")
        size: Number of log messages that have matched this template
    
    Example:
        >>> cluster = DrainCluster(
        ...     template_tokens=["Block", "<*>", "received"],
        ...     template_id="T00001",
        ...     size=150
        ... )
    """
    template_tokens: List[str]
    template_id: str
    size: int = 0


class DrainNode:
    """A node in the Drain prefix tree.
    
    The Drain algorithm organizes templates in a fixed-depth prefix tree:
    - Level 0: Root node
    - Level 1: Nodes indexed by token count (log length)
    - Levels 2 to depth: Nodes indexed by token values
    - Leaf level: Contains lists of template clusters
    
    This structure enables O(depth) lookup time regardless of the number of templates.
    
    Attributes:
        depth: Depth of this node in the tree (0 = root)
        children: Child nodes indexed by token string
        clusters: Template clusters at this node (only populated at leaf level)
    """
    
    def __init__(self, depth: int = 0) -> None:
        self.depth = depth
        self.children: Dict[str, "DrainNode"] = {}
        self.clusters: List[DrainCluster] = []


class DrainLogParser:
    """Drain-style log parser with a fixed-depth prefix tree.
    
    The Drain algorithm parses unstructured log messages into structured
    templates by building a prefix tree and using similarity matching.
    This implementation follows the original paper with optimizations for
    real-time streaming applications.
    
    Algorithm Overview:
        1. Tokenize log message and replace obvious parameters with <*>
        2. Navigate prefix tree by: token_count → prefix_tokens
        3. At leaf node, find best matching cluster by similarity
        4. If match found: merge template (generalize differing positions)
        5. If no match: create new cluster
    
    Attributes:
        depth: Maximum depth of the prefix tree (default: 4)
        sim_th: Similarity threshold for template matching (default: 0.4)
        max_children: Maximum children per tree node (default: 100)
        param_regex: Regex pattern for identifying parameters
        frozen: If True, no new templates will be created
        template_id_to_template: Mapping from template IDs to template strings
        
    Example:
        >>> parser = DrainLogParser()
        >>> template_id, template = parser.parse_message("Block 123 received from 10.0.0.1")
        >>> print(template)
        Block <*> received from <*>
        
        >>> # Freeze parser for inference (no new templates)
        >>> parser.freeze()
        >>> template_id, template = parser.parse_message("Unknown pattern xyz")
        >>> print(template_id)
        UNK
    
    Reference:
        He et al., "Drain: An Online Log Parsing Approach with Fixed Depth Tree" (2017)
    """

    def __init__(
        self,
        depth: int = 4,
        sim_th: float = 0.4,
        max_children: int = 100,
        max_templates: int = 50000,
        param_regex: re.Pattern = DEFAULT_PARAM_REGEX,
        thread_safe: bool = False,  
    ) -> None:
        """Initialize the Drain log parser.
        
        Args:
            depth: Maximum depth of prefix tree (minimum 2)
            sim_th: Similarity threshold for matching (0.0 to 1.0)
            max_children: Maximum children per node before using wildcard
            max_templates: Maximum number of templates to prevent memory issues
            param_regex: Compiled regex for parameter detection
            thread_safe: Enable thread-safe operations
        """
        self.depth = max(2, depth)
        self.sim_th = sim_th
        self.max_children = max_children
        self.max_templates = max_templates
        self.param_regex = param_regex
        self.root = DrainNode(depth=0)
        self._cluster_count = 0
        self.frozen = False
        self.template_id_to_template: Dict[str, str] = {}
        
        # Thread safety
        self._thread_safe = thread_safe
        self._lock = threading.Lock() if thread_safe else None

    def freeze(self) -> None:
        """Freeze the parser to prevent creation of new templates.
        
        After freezing, unknown log patterns will return ("UNK", "UNK").
        """
        self.frozen = True

    def unfreeze(self) -> None:
        """Unfreeze the parser to allow new template creation."""
        self.frozen = False

    def _next_template_id(self) -> str:
        """Generate the next unique template ID.
        
        Returns:
            Template ID string (e.g., "T00001")
            
        Raises:
            RuntimeError: If max_templates limit is reached
        """
        if self._cluster_count >= self.max_templates:
            raise RuntimeError(
                f"Maximum templates ({self.max_templates}) reached. "
                "Consider increasing max_templates or freezing the parser."
            )
        self._cluster_count += 1
        return f"T{self._cluster_count:05d}"

    def _tokenize(self, message: str) -> List[str]:
        """Tokenize a log message and replace parameters with wildcards.
        
        This is the first step in Drain parsing. The message is split by whitespace
        and tokens matching the parameter regex (numbers, IPs, hex) are replaced
        with the wildcard token <*>.
        
        Args:
            message: Raw log message text
            
        Returns:
            List of tokens with parameters replaced by "<*>"
            
        Example:
            >>> parser._tokenize("Block 123 from 10.0.0.1")
            ["Block", "<*>", "from", "<*>"]
            
            >>> parser._tokenize("Error 0x1A2B in module")
            ["Error", "<*>", "in", "module"]
        """
        tokens = message.strip().split()
        return [
            WILDCARD if self.param_regex.search(token) else token 
            for token in tokens
        ]
    
    def _has_numbers(self, token: str) -> bool:
        """Check if a token contains any numeric characters.
        
        Used for smarter tree routing - tokens with numbers are more likely
        to be variable and should be routed to wildcard nodes.
        
        Args:
            token: Token string to check
            
        Returns:
            True if token contains digits, False otherwise
        """
        return any(char.isdigit() for char in token)

    def _tree_search(self, tokens: List[str]) -> Optional[DrainCluster]:
        """Search the prefix tree for a matching template cluster.
        
        Navigates the tree structure:
        1. First level: by token count (all logs with same length grouped)
        2. Subsequent levels: by actual token values (prefix matching)
        3. At leaf: linear search through clusters with similarity check
        
        Args:
            tokens: Tokenized log message
            
        Returns:
            Matching DrainCluster if found with similarity >= threshold, None otherwise
            
        Time Complexity:
            O(depth + k) where k is the number of clusters at the leaf node
        """
        if not tokens:
            return None
            
        # Level 1: Navigate to node for this token count
        token_count = str(len(tokens))
        if token_count not in self.root.children:
            return None
        node = self.root.children[token_count]
        
        # Levels 2 to depth: Follow prefix tokens down the tree
        for i in range(1, min(self.depth, len(tokens))):
            key = tokens[i]
            if key in node.children:
                node = node.children[key]
            elif WILDCARD in node.children:
                node = node.children[WILDCARD]
            else:
                return None
                
        # At leaf node: Find best matching cluster
        return self._fast_match(node.clusters, tokens)

    def _fast_match(
        self, 
        clusters: List[DrainCluster], 
        tokens: List[str]
    ) -> Optional[DrainCluster]:
        """Find the best matching cluster above similarity threshold.
        
        Performs linear search through candidate clusters, computing similarity
        for each and tracking the best match. Uses tie-breaking by number of
        wildcards (prefers more specific templates).
        
        Args:
            clusters: Candidate clusters at current tree node
            tokens: Tokenized log message
            
        Returns:
            Best matching cluster if similarity >= sim_th, else None
            
        Note:
            Following the original Drain paper, wildcards are excluded from
            the similarity calculation to avoid inflating similarity scores.
        """
        if not clusters:
            return None
            
        max_sim = -1.0
        max_wildcards = -1
        best_cluster = None
        
        for cluster in clusters:
            sim, num_wildcards = self._seq_similarity(cluster.template_tokens, tokens)
            # Tie-breaker: prefer templates with more wildcards (more general)
            if sim > max_sim or (sim == max_sim and num_wildcards > max_wildcards):
                max_sim = sim
                max_wildcards = num_wildcards
                best_cluster = cluster
                
        if max_sim >= self.sim_th:
            return best_cluster
        return None

    @staticmethod
    def _seq_similarity(template_tokens: List[str], tokens: List[str]) -> Tuple[float, int]:
        """Calculate similarity between a template and token sequence.
        
        Similarity is computed as the ratio of matching non-wildcard tokens
        to the total number of template tokens. Wildcard positions are excluded
        from the similarity calculation (following the original Drain paper).
        
        Args:
            template_tokens: Tokens from existing template
            tokens: Tokens from new log message
            
        Returns:
            Tuple of (similarity_score, num_wildcards)
            - similarity_score: float between 0.0 and 1.0
            - num_wildcards: count of wildcard tokens in template
            
        Example:
            >>> DrainLogParser._seq_similarity(
            ...     ["Block", "<*>", "received", "from", "<*>"],
            ...     ["Block", "123", "received", "from", "10.0.0.1"]
            ... )
            (1.0, 2)  # 3 matching non-wildcards / 3 non-wildcards = 1.0
        """
        if not template_tokens:
            return 0.0, 0
            
        matches = 0
        num_wildcards = 0
        
        for tmpl_token, token in zip(template_tokens, tokens):
            if tmpl_token == WILDCARD:
                num_wildcards += 1
                continue  # Wildcards don't count toward similarity
            if tmpl_token == token:
                matches += 1
        
        # Avoid division by zero when all tokens are wildcards
        non_wildcard_count = len(template_tokens) - num_wildcards
        if non_wildcard_count == 0:
            return 1.0, num_wildcards  # All wildcards = perfect match
            
        return matches / non_wildcard_count, num_wildcards

    def _add_to_tree(self, cluster: DrainCluster) -> None:
        """Add a new template cluster to the prefix tree.
        
        Creates necessary intermediate nodes and adds the cluster at the
        appropriate leaf position. Uses number-aware routing: tokens containing
        digits are more likely to be routed to wildcard nodes.
        
        Args:
            cluster: The cluster to add
            
        Tree Structure:
            ROOT
            └── "5" (token count)
                └── "Block" (token[1])
                    └── "<*>" (token[2])
                        └── [clusters...]
        """
        tokens = cluster.template_tokens
        token_count = str(len(tokens))
        
        # Create token count node if needed (Level 1)
        if token_count not in self.root.children:
            self.root.children[token_count] = DrainNode(depth=1)
        node = self.root.children[token_count]
        
        # Navigate/create path down the tree (Levels 2 to depth)
        for i in range(1, min(self.depth, len(tokens))):
            key = tokens[i]
            
            if key not in node.children:
                # Number-aware routing (following LOGPAI implementation)
                if self._has_numbers(key):
                    # Tokens with numbers → route to wildcard
                    if WILDCARD not in node.children:
                        node.children[WILDCARD] = DrainNode(depth=i + 1)
                    node = node.children[WILDCARD]
                else:
                    # Check capacity before adding new node
                    if len(node.children) >= self.max_children:
                        # At capacity → use wildcard
                        if WILDCARD not in node.children:
                            node.children[WILDCARD] = DrainNode(depth=i + 1)
                        node = node.children[WILDCARD]
                    else:
                        # Add new specific node
                        node.children[key] = DrainNode(depth=i + 1)
                        node = node.children[key]
            else:
                node = node.children[key]
            
        # Add cluster to leaf node
        node.clusters.append(cluster)

    def _merge_template(self, cluster: DrainCluster, tokens: List[str]) -> None:
        """Update a template by merging with new tokens.
        
        This is how templates evolve to become more general. When a new log
        matches a template but has different values at some positions, those
        positions are replaced with wildcards.
        
        Args:
            cluster: Existing cluster to update
            tokens: New tokens to merge
            
        Example:
            Before:
                Template: ["Block", "<*>", "size", "100"]
                Tokens:   ["Block", "<*>", "size", "200"]
            
            After:
                Template: ["Block", "<*>", "size", "<*>"]
                
        Note:
            This is a key feature of Drain - templates automatically generalize
            as more logs are processed, without requiring manual rules.
        """
        new_tokens = [
            tmpl_token if tmpl_token == token else WILDCARD
            for tmpl_token, token in zip(cluster.template_tokens, tokens)
        ]
        cluster.template_tokens = new_tokens
        cluster.size += 1
        self.template_id_to_template[cluster.template_id] = " ".join(new_tokens)

    def parse_message(self, message: str) -> Tuple[str, str]:
        """Parse a log message and extract its template.
        
        This is the main entry point for parsing logs.
        
        Args:
            message: Raw log message (without timestamp)
            
        Returns:
            Tuple of (template_id, template_text)
            Returns ("EMPTY", "") for empty messages
            Returns ("UNK", "UNK") for unknown patterns when frozen
            
        Example:
            >>> parser.parse_message("Block 123 received from 10.0.0.1")
            ("T00001", "Block <*> received from <*>")
        """
        # Handle empty messages
        if not message or not message.strip():
            return "EMPTY", ""
        
        # Use lock if thread-safe mode is enabled
        if self._lock:
            with self._lock:
                return self._parse_message_internal(message)
        return self._parse_message_internal(message)
    
    def _parse_message_internal(self, message: str) -> Tuple[str, str]:
        """Internal parsing logic (not thread-safe).
        
        Args:
            message: Raw log message
            
        Returns:
            Tuple of (template_id, template_text)
        """
        tokens = self._tokenize(message)
        
        if not tokens:
            return "EMPTY", ""
        
        # Search for existing matching template
        cluster = self._tree_search(tokens)
        
        if cluster is None:
            # No match found
            if self.frozen:
                return "UNK", "UNK"
                
            # Create new template
            template_id = self._next_template_id()
            cluster = DrainCluster(
                template_tokens=tokens,
                template_id=template_id,
                size=1
            )
            self._add_to_tree(cluster)
            self.template_id_to_template[template_id] = " ".join(tokens)
            return template_id, self.template_id_to_template[template_id]
        
        # Found match - merge and return
        self._merge_template(cluster, tokens)
        return cluster.template_id, self.template_id_to_template[cluster.template_id]

    def get_template(self, template_id: str) -> Optional[str]:
        """Get template text by ID.
        
        Args:
            template_id: Template ID (e.g., "T00001")
            
        Returns:
            Template text or None if not found
        """
        return self.template_id_to_template.get(template_id)

    @property
    def num_templates(self) -> int:
        """Return the current number of templates."""
        return self._cluster_count

    def get_stats(self) -> Dict[str, any]:
        """Get comprehensive parser statistics.
        
        Returns:
            Dictionary with parser statistics including:
            - num_templates: Current template count
            - max_templates: Maximum allowed templates
            - frozen: Whether parser is frozen
            - tree_depth: Configured tree depth
            - sim_threshold: Similarity threshold
        """
        return {
            "num_templates": self._cluster_count,
            "max_templates": self.max_templates,
            "frozen": self.frozen,
            "tree_depth": self.depth,
            "sim_threshold": self.sim_th,
            "max_children": self.max_children,
        }
    
    def get_all_templates(self) -> Dict[str, str]:
        """Get all discovered templates.
        
        Returns:
            Dictionary mapping template_id to template text
        """
        return dict(self.template_id_to_template)
    
    def reset(self) -> None:
        """Reset the parser to initial state.
        
        Clears all learned templates and resets the tree structure.
        Useful for retraining or testing.
        """
        self.root = DrainNode(depth=0)
        self._cluster_count = 0
        self.frozen = False
        self.template_id_to_template.clear()


def extract_timestamp(raw_line: str) -> Tuple[float, str]:
    """Extract timestamp from beginning of a log line.
    
    Supports multiple timestamp formats commonly found in log files:
    - ISO 8601: 2024-01-15T10:30:00Z, 2024-01-15 10:30:00+00:00
    - Unix timestamp: 1705312200, 1705312200.123
    
    Args:
        raw_line: Full log line with timestamp at the beginning
        
    Returns:
        Tuple of (timestamp_seconds, remaining_message)
        - timestamp_seconds: Unix timestamp as float (supports sub-second)
        - remaining_message: Log message with timestamp removed
        
    Raises:
        ValueError: If no recognized timestamp format found
        
    Example:
        >>> extract_timestamp("2024-01-15T10:30:00Z Block received")
        (1705315800.0, "Block received")
        
        >>> extract_timestamp("1705312200 Error occurred")
        (1705312200.0, "Error occurred")
    """
    raw_line = raw_line.strip()
    
    if not raw_line:
        raise ValueError("Empty log line")
    
    for pattern in DEFAULT_TS_PATTERNS:
        match = pattern.match(raw_line)
        if match:
            ts_text = match.group(1)
            remainder = raw_line[match.end():].lstrip(" -")
            
            # ISO format
            if pattern is DEFAULT_TS_PATTERNS[0]:
                iso_text = ts_text.replace("Z", "+00:00")
                try:
                    dt = datetime.fromisoformat(iso_text)
                except ValueError:
                    # Try without timezone
                    dt = datetime.fromisoformat(ts_text.replace("Z", ""))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt.timestamp(), remainder
            
            # Unix timestamp
            return float(ts_text), remainder
    
    raise ValueError(f"No timestamp found in log line: {raw_line[:50]}...")


def parse_raw_lines(
    raw_lines: Iterable[str],
    parser: DrainLogParser,
    timestamp_extractor: Callable[[str], Tuple[float, str]] = extract_timestamp,
    freeze: bool = False,
    skip_errors: bool = True,
) -> List[LogEvent]:
    """Parse multiple raw log lines into LogEvent objects.
    
    Args:
        raw_lines: Iterable of raw log lines
        parser: DrainLogParser instance to use
        timestamp_extractor: Function to extract timestamp from line
        freeze: If True, freeze parser before processing
        skip_errors: If True, skip lines that fail to parse
        
    Returns:
        List of LogEvent objects
        
    Example:
        >>> parser = DrainLogParser()
        >>> lines = ["2024-01-15T10:00:00Z Block 123 received"]
        >>> events = parse_raw_lines(lines, parser)
    """
    events: List[LogEvent] = []
    
    if freeze:
        parser.freeze()
        
    for raw in raw_lines:
        try:
            if not raw or not raw.strip():
                continue
            timestamp, message = timestamp_extractor(raw)
            template_id, template = parser.parse_message(message)
            events.append(LogEvent(
                timestamp=timestamp,
                template_id=template_id,
                template=template,
                raw=raw
            ))
        except ValueError as e:
            if not skip_errors:
                raise
            # Skip lines with parsing errors
            continue
            
    return events
