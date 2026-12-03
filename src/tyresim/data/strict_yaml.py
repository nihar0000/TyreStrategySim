"""
Strict YAML loading for the hand-curated config files (nominations, venues).

Plain yaml.safe_load keeps the last of two identical keys without a word, so
a round pasted twice with different values would silently win. Every
hand-curated file goes through this loader instead.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    from pathlib import Path


class DuplicateKeyError(yaml.YAMLError):
    """A mapping in the file has the same key twice."""


class StrictLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate keys."""


def _no_duplicates(
    loader: StrictLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[object, object]:
    seen: set[object] = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            msg = f"duplicate key {key!r} at line {key_node.start_mark.line + 1}"
            raise DuplicateKeyError(msg)
        seen.add(key)
    return loader.construct_mapping(node, deep=deep)


StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _no_duplicates)


def load_strict(path: Path) -> object:
    """Parse a YAML file, rejecting duplicate keys.

    Raises OSError if the file can't be read and yaml.YAMLError (including
    DuplicateKeyError) if it isn't valid YAML; callers turn both into their
    own error type with the file's name.
    """
    return yaml.load(path.read_text(encoding="utf-8"), Loader=StrictLoader)  # noqa: S506


def as_int(value: object) -> int:
    """An integer key ("2024" or 2024), never a bool. Raises ValueError."""
    if isinstance(value, bool):
        msg = f"expected an integer, got {value!r}"
        raise ValueError(msg)
    return int(str(value))
