"""Inspect an OpenHLM LeRobot demonstration before simulator replay."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Mapping
from numbers import Real
from pathlib import Path

from ora.data.robots import G1_OPENHLM_EMBODIMENT_ID, get_robot_config

_FRAME_COLUMNS = ("episode_index", "frame_index", "timestamp", "state", "actions")


def summarize_episode(rows: Iterable[Mapping]) -> dict:
    """Validate a complete episode's motion columns and report its duration."""
    robot = get_robot_config(G1_OPENHLM_EMBODIMENT_ID)
    frame_count = 0
    episode_index = first_timestamp = previous_timestamp = None
    for row in rows:
        if frame_count == 0:
            episode_index = row["episode_index"]
        if row["episode_index"] != episode_index or row["frame_index"] != frame_count:
            raise ValueError(f"Expected episode {episode_index} frame {frame_count} in order")
        timestamp = row["timestamp"]
        if (
            not isinstance(timestamp, Real)
            or not math.isfinite(timestamp)
            or (previous_timestamp is not None and timestamp <= previous_timestamp)
        ):
            raise ValueError(f"Invalid or non-increasing timestamp at frame {frame_count}")
        if first_timestamp is None:
            first_timestamp = timestamp
        previous_timestamp = timestamp
        for column, dim in (("state", robot.state.dim), ("actions", robot.action.dim)):
            vector = row[column]
            if (
                not isinstance(vector, (list, tuple))
                or len(vector) != dim
                or not all(isinstance(value, Real) and math.isfinite(value) for value in vector)
            ):
                raise ValueError(f"Expected {dim} finite values in {column} at frame {frame_count}")
        frame_count += 1

    if first_timestamp is None:
        raise ValueError("The demonstration contains no frames")
    return {
        "embodiment": robot.embodiment_id,
        "episode_index": episode_index,
        "frames": frame_count,
        "duration_seconds": previous_timestamp - first_timestamp,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path, help="One OpenHLM LeRobot episode Parquet file")
    args = parser.parse_args()
    try:
        from pyarrow.parquet import ParquetFile
    except ImportError:
        parser.exit(2, "This command requires PyArrow. Install it in the environment running Ora.\n")

    try:
        with ParquetFile(args.episode) as episode:
            robot = get_robot_config(G1_OPENHLM_EMBODIMENT_ID)
            missing = set((*_FRAME_COLUMNS, *robot.camera_names)) - set(episode.schema_arrow.names)
            if missing:
                raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
            rows = (row for batch in episode.iter_batches(columns=_FRAME_COLUMNS) for row in batch.to_pylist())
            summary = summarize_episode(rows)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{args.episode}: {exc}\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
