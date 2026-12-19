from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import shutil
import sys
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from typing import Any

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


LOGGER = logging.getLogger("prepare_robotwin_clean_dataset")

DEFAULT_SOURCE_ROOT = Path(
    "data/robotwin2.0/robotwin2.0"
)
DEFAULT_OUTPUT_ROOT = Path(
    "data/robotwin2.0.clean"
)

EXPECTED_CAMERA_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
REQUIRED_PARQUET_COLUMNS = {
    "observation.state",
    "action",
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
}


@dataclass(frozen=True)
class ConversionPlan:
    source_info: dict[str, Any]
    selected_episodes: list[tuple[int, dict[str, Any]]]
    clean_task_strings: set[str]
    old_task_to_new: dict[int, int]
    new_task_records: list[dict[str, Any]]
    video_keys: tuple[str, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select the clean episodes from the full FastWAM RoboTwin 2.0 "
            "release and rebuild a self-contained LeRobot v2.1 dataset."
        )
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_SOURCE_ROOT,
        help="Extracted full dataset root containing data/, videos/, and meta/.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Final clean dataset root (default: sibling robotwin2.0.clean).",
    )
    parser.add_argument(
        "--task-blocks",
        type=int,
        default=50,
        help="Number of task blocks in the release (default: 50).",
    )
    parser.add_argument(
        "--episodes-per-block",
        type=int,
        default=550,
        help="Episodes in each full task block (default: 550).",
    )
    parser.add_argument(
        "--clean-episodes-per-block",
        type=int,
        default=50,
        help="Leading clean episodes retained from each block (default: 50).",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=100,
        help="Log progress every N converted or validated episodes.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Replace an existing output only after the newly staged dataset "
            "has passed validation. Existing cache/ contents are preserved "
            "unchanged. Also removes a stale .incomplete directory."
        ),
    )
    return parser.parse_args()


def build_conversion_plan(args: argparse.Namespace) -> ConversionPlan:
    source_root = args.source_root
    info_path = source_root / "meta" / "info.json"
    episodes_path = source_root / "meta" / "episodes.jsonl"
    tasks_path = source_root / "meta" / "tasks.jsonl"
    stats_path = source_root / "meta" / "episodes_stats.jsonl"

    required_paths = (info_path, episodes_path, tasks_path, stats_path)
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "The source dataset is not fully extracted. Missing:\n  "
            + "\n  ".join(missing)
        )

    with info_path.open("r", encoding="utf-8") as handle:
        source_info = json.load(handle)

    expected_source_episodes = args.task_blocks * args.episodes_per_block
    if source_info.get("codebase_version") != "v2.1":
        raise ValueError(
            "Expected LeRobot codebase_version 'v2.1', got "
            f"{source_info.get('codebase_version')!r}."
        )
    if source_info.get("total_episodes") != expected_source_episodes:
        raise ValueError(
            "The task-block layout does not match source info.json: "
            f"{args.task_blocks} * {args.episodes_per_block} = "
            f"{expected_source_episodes}, but total_episodes is "
            f"{source_info.get('total_episodes')}."
        )
    if not 0 < args.clean_episodes_per_block <= args.episodes_per_block:
        raise ValueError(
            "--clean-episodes-per-block must be between 1 and "
            "--episodes-per-block."
        )

    features = source_info.get("features", {})
    missing_columns = REQUIRED_PARQUET_COLUMNS - set(features)
    if missing_columns:
        raise ValueError(
            f"Source info.json is missing features: {sorted(missing_columns)}"
        )
    for key in ("observation.state", "action"):
        if features[key].get("shape") != [14]:
            raise ValueError(
                f"Expected {key} shape [14], got {features[key].get('shape')}."
            )

    video_keys = tuple(
        key for key, feature in features.items() if feature.get("dtype") == "video"
    )
    if set(video_keys) != set(EXPECTED_CAMERA_KEYS):
        raise ValueError(
            "Unexpected camera set. Expected "
            f"{list(EXPECTED_CAMERA_KEYS)}, got {list(video_keys)}."
        )

    fps = source_info.get("fps")
    for video_key in video_keys:
        video_fps = features[video_key].get("info", {}).get("video.fps")
        if video_fps != fps:
            raise ValueError(
                f"FPS mismatch for {video_key}: dataset={fps}, video={video_fps}."
            )
    for template_name in ("data_path", "video_path"):
        template = source_info.get(template_name)
        if not isinstance(template, str):
            raise ValueError(f"info.json has no valid {template_name!r} template.")
        try:
            template.format(
                episode_chunk=0,
                episode_index=0,
                video_key=video_keys[0],
            )
        except (KeyError, ValueError) as error:
            raise ValueError(
                f"Invalid {template_name!r} template: {template!r}"
            ) from error

    selected_source_ids = [
        block_index * args.episodes_per_block + local_episode_index
        for block_index in range(args.task_blocks)
        for local_episode_index in range(args.clean_episodes_per_block)
    ]
    selected_source_id_set = set(selected_source_ids)
    selected_by_id: dict[int, dict[str, Any]] = {}

    LOGGER.info("Reading episode metadata and selecting clean demonstrations")
    source_episode_count = 0
    with episodes_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle):
            record = json.loads(line)
            episode_index = record.get("episode_index")
            if episode_index != line_number:
                raise ValueError(
                    f"Source episodes.jsonl is not contiguous at line "
                    f"{line_number}: episode_index={episode_index}."
                )
            if not isinstance(record.get("tasks"), list) or not all(
                isinstance(task, str) for task in record["tasks"]
            ):
                raise ValueError(
                    f"Episode {episode_index} has an invalid tasks list."
                )
            if not isinstance(record.get("length"), int) or record["length"] <= 0:
                raise ValueError(
                    f"Episode {episode_index} has invalid length "
                    f"{record.get('length')!r}."
                )
            if episode_index in selected_source_id_set:
                selected_by_id[episode_index] = record
            source_episode_count += 1

    if source_episode_count != expected_source_episodes:
        raise ValueError(
            f"episodes.jsonl contains {source_episode_count} records; expected "
            f"{expected_source_episodes}."
        )
    missing_episode_ids = selected_source_id_set - set(selected_by_id)
    if missing_episode_ids:
        raise ValueError(
            "Clean episode metadata is incomplete; missing source IDs such as "
            f"{sorted(missing_episode_ids)[:10]}."
        )

    selected_episodes = [
        (source_id, selected_by_id[source_id]) for source_id in selected_source_ids
    ]
    clean_task_strings = {
        task
        for _, episode in selected_episodes
        for task in episode["tasks"]
    }

    LOGGER.info(
        "Scanning task metadata to remap %d clean instruction strings",
        len(clean_task_strings),
    )
    old_task_to_new: dict[int, int] = {}
    task_string_to_new: dict[str, int] = {}
    new_task_records: list[dict[str, Any]] = []
    source_task_count = 0
    with tasks_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle):
            record = json.loads(line)
            old_task_index = record.get("task_index")
            task = record.get("task")
            if old_task_index != line_number:
                raise ValueError(
                    f"Source tasks.jsonl is not contiguous at line {line_number}: "
                    f"task_index={old_task_index}."
                )
            if not isinstance(task, str):
                raise ValueError(f"Task {old_task_index} is not a string.")

            if task in clean_task_strings:
                if task not in task_string_to_new:
                    new_task_index = len(new_task_records)
                    task_string_to_new[task] = new_task_index
                    new_task_records.append(
                        {"task_index": new_task_index, "task": task}
                    )
                old_task_to_new[old_task_index] = task_string_to_new[task]

            source_task_count += 1
            if source_task_count % 100_000 == 0:
                LOGGER.info(
                    "Scanned %d source tasks; matched %d clean tasks",
                    source_task_count,
                    len(new_task_records),
                )

    if source_task_count != source_info.get("total_tasks"):
        raise ValueError(
            f"tasks.jsonl contains {source_task_count} records, but info.json "
            f"declares {source_info.get('total_tasks')}."
        )
    missing_task_strings = clean_task_strings - set(task_string_to_new)
    if missing_task_strings:
        raise ValueError(
            "Some instructions referenced by clean episodes are missing from "
            f"tasks.jsonl, for example: {sorted(missing_task_strings)[:3]}"
        )

    LOGGER.info(
        "Plan ready: %d clean episodes, %d frames, %d unique tasks, %d videos",
        len(selected_episodes),
        sum(episode["length"] for _, episode in selected_episodes),
        len(new_task_records),
        len(selected_episodes) * len(video_keys),
    )
    return ConversionPlan(
        source_info=source_info,
        selected_episodes=selected_episodes,
        clean_task_strings=clean_task_strings,
        old_task_to_new=old_task_to_new,
        new_task_records=new_task_records,
        video_keys=video_keys,
    )


def convert_dataset(
    args: argparse.Namespace,
    plan: ConversionPlan,
    staging_root: Path,
) -> dict[str, Any]:
    source_root = args.source_root
    source_info = plan.source_info
    chunk_size = int(source_info["chunks_size"])
    fps = float(source_info["fps"])
    data_template = source_info["data_path"]
    video_template = source_info["video_path"]

    (staging_root / "meta").mkdir(parents=True)
    tasks_output_path = staging_root / "meta" / "tasks.jsonl"
    with tasks_output_path.open("w", encoding="utf-8") as handle:
        for record in plan.new_task_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    episodes_output_path = staging_root / "meta" / "episodes.jsonl"
    episode_summaries: dict[int, dict[str, Any]] = {}
    global_frame_index = 0
    parquet_compression: str | None = None

    LOGGER.info("Converting Parquet files and hard-linking videos")
    with episodes_output_path.open("w", encoding="utf-8") as episodes_handle:
        for new_episode_index, (source_episode_index, source_episode) in enumerate(
            plan.selected_episodes
        ):
            source_episode_chunk = source_episode_index // chunk_size
            output_episode_chunk = new_episode_index // chunk_size
            source_parquet_path = source_root / data_template.format(
                episode_chunk=source_episode_chunk,
                episode_index=source_episode_index,
            )
            output_parquet_path = staging_root / data_template.format(
                episode_chunk=output_episode_chunk,
                episode_index=new_episode_index,
            )
            if not source_parquet_path.is_file():
                raise FileNotFoundError(
                    f"Missing source Parquet: {source_parquet_path}"
                )

            parquet_file = pq.ParquetFile(source_parquet_path)
            if parquet_compression is None:
                parquet_compression = (
                    parquet_file.metadata.row_group(0).column(0).compression.lower()
                )
                LOGGER.info(
                    "Preserving source Parquet compression: %s",
                    parquet_compression,
                )
            table = parquet_file.read()
            missing_columns = REQUIRED_PARQUET_COLUMNS - set(table.column_names)
            if missing_columns:
                raise ValueError(
                    f"{source_parquet_path} is missing columns "
                    f"{sorted(missing_columns)}."
                )

            episode_length = int(source_episode["length"])
            if table.num_rows != episode_length:
                raise ValueError(
                    f"Episode {source_episode_index}: metadata length "
                    f"{episode_length} != Parquet rows {table.num_rows}."
                )

            frame_indices = np.asarray(
                table["frame_index"].combine_chunks().to_numpy(), dtype=np.int64
            )
            timestamps = np.asarray(
                table["timestamp"].combine_chunks().to_numpy(), dtype=np.float64
            )
            source_episode_indices = np.asarray(
                table["episode_index"].combine_chunks().to_numpy(), dtype=np.int64
            )
            source_task_indices = np.asarray(
                table["task_index"].combine_chunks().to_numpy(), dtype=np.int64
            )
            expected_frame_indices = np.arange(episode_length, dtype=np.int64)
            if not np.array_equal(frame_indices, expected_frame_indices):
                raise ValueError(
                    f"Episode {source_episode_index} has non-contiguous frame_index."
                )
            if not np.all(source_episode_indices == source_episode_index):
                raise ValueError(
                    f"Episode {source_episode_index} has inconsistent "
                    "episode_index values in Parquet."
                )
            if not np.allclose(
                timestamps,
                expected_frame_indices / fps,
                rtol=0.0,
                atol=max(1e-6, 1e-4 / fps),
            ):
                raise ValueError(
                    f"Episode {source_episode_index} timestamps are not at {fps:g} Hz."
                )

            try:
                new_task_indices = np.fromiter(
                    (
                        plan.old_task_to_new[int(task_index)]
                        for task_index in source_task_indices
                    ),
                    dtype=np.int64,
                    count=episode_length,
                )
            except KeyError as error:
                raise ValueError(
                    f"Episode {source_episode_index} references source task_index "
                    f"{error.args[0]}, which was not declared by its clean "
                    "episode metadata."
                ) from error

            new_episode_indices = np.full(
                episode_length, new_episode_index, dtype=np.int64
            )
            new_global_indices = np.arange(
                global_frame_index,
                global_frame_index + episode_length,
                dtype=np.int64,
            )
            replacement_columns = {
                "episode_index": new_episode_indices,
                "index": new_global_indices,
                "task_index": new_task_indices,
            }
            for column_name, values in replacement_columns.items():
                column_position = table.schema.get_field_index(column_name)
                field = table.schema.field(column_position)
                table = table.set_column(
                    column_position,
                    field,
                    pa.array(values, type=field.type),
                )

            output_parquet_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_parquet_path = output_parquet_path.with_suffix(".parquet.tmp")
            pq.write_table(
                table,
                temporary_parquet_path,
                compression=parquet_compression,
            )
            os.replace(temporary_parquet_path, output_parquet_path)

            output_episode = copy.deepcopy(source_episode)
            output_episode["episode_index"] = new_episode_index
            episodes_handle.write(
                json.dumps(output_episode, ensure_ascii=False) + "\n"
            )

            for video_key in plan.video_keys:
                source_video_path = source_root / video_template.format(
                    episode_chunk=source_episode_chunk,
                    video_key=video_key,
                    episode_index=source_episode_index,
                )
                output_video_path = staging_root / video_template.format(
                    episode_chunk=output_episode_chunk,
                    video_key=video_key,
                    episode_index=new_episode_index,
                )
                if not source_video_path.is_file() or source_video_path.stat().st_size == 0:
                    raise FileNotFoundError(
                        f"Missing or empty source video: {source_video_path}"
                    )
                output_video_path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(source_video_path, output_video_path)
                except OSError as error:
                    raise OSError(
                        f"Could not hard-link {source_video_path} to "
                        f"{output_video_path}. Source and output must be on the "
                        "same filesystem."
                    ) from error

            episode_summaries[source_episode_index] = {
                "new_episode_index": new_episode_index,
                "length": episode_length,
                "global_index_start": global_frame_index,
                "task_indices": new_task_indices,
            }
            global_frame_index += episode_length

            completed = new_episode_index + 1
            if completed % args.log_every == 0 or completed == len(
                plan.selected_episodes
            ):
                LOGGER.info(
                    "Converted %d/%d episodes (%d frames)",
                    completed,
                    len(plan.selected_episodes),
                    global_frame_index,
                )

    LOGGER.info("Rewriting per-episode statistics for remapped indices")
    source_stats_path = source_root / "meta" / "episodes_stats.jsonl"
    output_stats_path = staging_root / "meta" / "episodes_stats.jsonl"
    written_stats = 0
    with source_stats_path.open("r", encoding="utf-8") as source_handle, \
            output_stats_path.open("w", encoding="utf-8") as output_handle:
        for line_number, line in enumerate(source_handle):
            record = json.loads(line)
            source_episode_index = record.get("episode_index")
            if source_episode_index != line_number:
                raise ValueError(
                    f"Source episodes_stats.jsonl is not contiguous at line "
                    f"{line_number}: episode_index={source_episode_index}."
                )
            summary = episode_summaries.get(source_episode_index)
            if summary is None:
                continue

            output_record = copy.deepcopy(record)
            new_episode_index = int(summary["new_episode_index"])
            episode_length = int(summary["length"])
            global_index_start = int(summary["global_index_start"])
            output_record["episode_index"] = new_episode_index

            scalar_values = {
                "episode_index": np.full(
                    episode_length, new_episode_index, dtype=np.int64
                ),
                "index": np.arange(
                    global_index_start,
                    global_index_start + episode_length,
                    dtype=np.int64,
                ),
                "task_index": np.asarray(summary["task_indices"], dtype=np.int64),
            }
            for key, values in scalar_values.items():
                output_record["stats"][key] = {
                    "min": [int(values.min())],
                    "max": [int(values.max())],
                    "mean": [float(values.mean())],
                    "std": [float(values.std(ddof=0))],
                    "count": [episode_length],
                }

            output_handle.write(
                json.dumps(output_record, ensure_ascii=False) + "\n"
            )
            written_stats += 1

    if written_stats != len(plan.selected_episodes):
        raise ValueError(
            f"Wrote statistics for {written_stats} episodes; expected "
            f"{len(plan.selected_episodes)}."
        )

    output_info = copy.deepcopy(source_info)
    output_info.update(
        {
            "total_episodes": len(plan.selected_episodes),
            "total_frames": global_frame_index,
            "total_tasks": len(plan.new_task_records),
            "total_videos": len(plan.selected_episodes) * len(plan.video_keys),
            "total_chunks": math.ceil(len(plan.selected_episodes) / chunk_size),
            "splits": {"train": f"0:{len(plan.selected_episodes)}"},
        }
    )
    with (staging_root / "meta" / "info.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(output_info, handle, ensure_ascii=False, indent=4)
        handle.write("\n")

    return output_info


def validate_dataset(
    args: argparse.Namespace,
    plan: ConversionPlan,
    dataset_root: Path,
    expected_info: dict[str, Any],
) -> None:
    LOGGER.info("Starting full integrity validation of %s", dataset_root)
    meta_root = dataset_root / "meta"
    with (meta_root / "info.json").open("r", encoding="utf-8") as handle:
        actual_info = json.load(handle)
    for key in (
        "codebase_version",
        "robot_type",
        "fps",
        "total_episodes",
        "total_frames",
        "total_tasks",
        "total_videos",
        "total_chunks",
        "chunks_size",
        "splits",
        "data_path",
        "video_path",
        "features",
    ):
        if actual_info.get(key) != expected_info.get(key):
            raise ValueError(
                f"Output info.json field {key!r} does not match the conversion plan."
            )

    task_texts: list[str] = []
    with (meta_root / "tasks.jsonl").open("r", encoding="utf-8") as handle:
        for expected_task_index, line in enumerate(handle):
            record = json.loads(line)
            if record.get("task_index") != expected_task_index:
                raise ValueError(
                    f"Output tasks.jsonl is not contiguous at task "
                    f"{expected_task_index}."
                )
            if not isinstance(record.get("task"), str):
                raise ValueError(
                    f"Output task {expected_task_index} is not a string."
                )
            task_texts.append(record["task"])
    if len(task_texts) != expected_info["total_tasks"]:
        raise ValueError(
            f"Output has {len(task_texts)} task records; expected "
            f"{expected_info['total_tasks']}."
        )
    if len(set(task_texts)) != len(task_texts):
        raise ValueError("Output tasks.jsonl contains duplicate task strings.")
    task_text_set = set(task_texts)

    data_template = actual_info["data_path"]
    video_template = actual_info["video_path"]
    chunk_size = int(actual_info["chunks_size"])
    fps = float(actual_info["fps"])
    observed_task_ids: set[int] = set()
    total_frames = 0
    total_videos = 0

    episodes_path = meta_root / "episodes.jsonl"
    stats_path = meta_root / "episodes_stats.jsonl"
    with episodes_path.open("r", encoding="utf-8") as episodes_handle, \
            stats_path.open("r", encoding="utf-8") as stats_handle:
        paired_lines = zip_longest(episodes_handle, stats_handle)
        for expected_episode_index, pair in enumerate(paired_lines):
            episode_line, stats_line = pair
            if episode_line is None or stats_line is None:
                raise ValueError(
                    "episodes.jsonl and episodes_stats.jsonl have different lengths."
                )
            if expected_episode_index >= len(plan.selected_episodes):
                raise ValueError("Output episode metadata contains extra records.")

            episode = json.loads(episode_line)
            stats_record = json.loads(stats_line)
            if episode.get("episode_index") != expected_episode_index:
                raise ValueError(
                    f"Output episodes.jsonl is not contiguous at episode "
                    f"{expected_episode_index}."
                )
            if stats_record.get("episode_index") != expected_episode_index:
                raise ValueError(
                    f"Output statistics are not contiguous at episode "
                    f"{expected_episode_index}."
                )

            episode_length = episode.get("length")
            if not isinstance(episode_length, int) or episode_length <= 0:
                raise ValueError(
                    f"Output episode {expected_episode_index} has invalid length."
                )
            episode_task_strings = set(episode.get("tasks", []))
            if not episode_task_strings.issubset(task_text_set):
                raise ValueError(
                    f"Output episode {expected_episode_index} declares an unknown task."
                )

            output_chunk = expected_episode_index // chunk_size
            parquet_path = dataset_root / data_template.format(
                episode_chunk=output_chunk,
                episode_index=expected_episode_index,
            )
            if not parquet_path.is_file():
                raise FileNotFoundError(f"Missing output Parquet: {parquet_path}")
            table = pq.read_table(parquet_path)
            if table.num_rows != episode_length:
                raise ValueError(
                    f"Output episode {expected_episode_index}: Parquet has "
                    f"{table.num_rows} rows, metadata declares {episode_length}."
                )
            missing_columns = REQUIRED_PARQUET_COLUMNS - set(table.column_names)
            if missing_columns:
                raise ValueError(
                    f"Output episode {expected_episode_index} is missing columns "
                    f"{sorted(missing_columns)}."
                )

            frame_indices = np.asarray(
                table["frame_index"].combine_chunks().to_numpy(), dtype=np.int64
            )
            episode_indices = np.asarray(
                table["episode_index"].combine_chunks().to_numpy(), dtype=np.int64
            )
            global_indices = np.asarray(
                table["index"].combine_chunks().to_numpy(), dtype=np.int64
            )
            task_indices = np.asarray(
                table["task_index"].combine_chunks().to_numpy(), dtype=np.int64
            )
            timestamps = np.asarray(
                table["timestamp"].combine_chunks().to_numpy(), dtype=np.float64
            )
            expected_frames = np.arange(episode_length, dtype=np.int64)
            expected_global_indices = np.arange(
                total_frames, total_frames + episode_length, dtype=np.int64
            )
            if not np.array_equal(frame_indices, expected_frames):
                raise ValueError(
                    f"Output episode {expected_episode_index} has invalid frame_index."
                )
            if not np.all(episode_indices == expected_episode_index):
                raise ValueError(
                    f"Output episode {expected_episode_index} has invalid "
                    "episode_index values."
                )
            if not np.array_equal(global_indices, expected_global_indices):
                raise ValueError(
                    f"Output episode {expected_episode_index} breaks global index "
                    "continuity."
                )
            if not np.allclose(
                timestamps,
                expected_frames / fps,
                rtol=0.0,
                atol=max(1e-6, 1e-4 / fps),
            ):
                raise ValueError(
                    f"Output episode {expected_episode_index} has invalid timestamps."
                )
            if np.any(task_indices < 0) or np.any(
                task_indices >= expected_info["total_tasks"]
            ):
                raise ValueError(
                    f"Output episode {expected_episode_index} has out-of-range "
                    "task_index values."
                )
            used_task_strings = {task_texts[index] for index in task_indices}
            if not used_task_strings.issubset(episode_task_strings):
                raise ValueError(
                    f"Output episode {expected_episode_index} uses a task_index "
                    "not declared by its episode metadata."
                )
            observed_task_ids.update(int(index) for index in task_indices)

            state = np.asarray(
                table["observation.state"].combine_chunks().to_pylist(),
                dtype=np.float32,
            )
            action = np.asarray(
                table["action"].combine_chunks().to_pylist(), dtype=np.float32
            )
            if state.shape != (episode_length, 14):
                raise ValueError(
                    f"Output episode {expected_episode_index} state shape is "
                    f"{state.shape}, expected {(episode_length, 14)}."
                )
            if action.shape != (episode_length, 14):
                raise ValueError(
                    f"Output episode {expected_episode_index} action shape is "
                    f"{action.shape}, expected {(episode_length, 14)}."
                )
            if not np.isfinite(state).all() or not np.isfinite(action).all():
                raise ValueError(
                    f"Output episode {expected_episode_index} contains non-finite "
                    "state/action values."
                )
            for array_name, array in (("state", state), ("action", action)):
                grippers = array[:, (6, 13)]
                if np.any(grippers < -1e-5) or np.any(grippers > 1.0 + 1e-5):
                    raise ValueError(
                        f"Output episode {expected_episode_index} has {array_name} "
                        "gripper values outside [0, 1]."
                    )

            scalar_values = {
                "episode_index": episode_indices,
                "index": global_indices,
                "task_index": task_indices,
            }
            for key, values in scalar_values.items():
                expected_stats = {
                    "min": [int(values.min())],
                    "max": [int(values.max())],
                    "mean": [float(values.mean())],
                    "std": [float(values.std(ddof=0))],
                    "count": [episode_length],
                }
                actual_stats = stats_record.get("stats", {}).get(key)
                if actual_stats is None:
                    raise ValueError(
                        f"Output episode {expected_episode_index} has no stats for "
                        f"{key}."
                    )
                for statistic_name, expected_value in expected_stats.items():
                    actual_value = actual_stats.get(statistic_name)
                    if not np.allclose(
                        actual_value, expected_value, rtol=1e-12, atol=1e-12
                    ):
                        raise ValueError(
                            f"Output episode {expected_episode_index} has invalid "
                            f"{key}.{statistic_name} statistics."
                        )

            source_episode_index = plan.selected_episodes[expected_episode_index][0]
            source_chunk = source_episode_index // chunk_size
            for video_key in plan.video_keys:
                source_video_path = args.source_root / video_template.format(
                    episode_chunk=source_chunk,
                    video_key=video_key,
                    episode_index=source_episode_index,
                )
                output_video_path = dataset_root / video_template.format(
                    episode_chunk=output_chunk,
                    video_key=video_key,
                    episode_index=expected_episode_index,
                )
                if not output_video_path.is_file() or output_video_path.stat().st_size == 0:
                    raise FileNotFoundError(
                        f"Missing or empty output video: {output_video_path}"
                    )
                source_stat = source_video_path.stat()
                output_stat = output_video_path.stat()
                if (
                    source_stat.st_dev != output_stat.st_dev
                    or source_stat.st_ino != output_stat.st_ino
                ):
                    raise ValueError(
                        f"Output video is not a hard link to its source: "
                        f"{output_video_path}"
                    )

                video_feature = actual_info["features"][video_key]
                video_info = video_feature["info"]
                with av.open(str(output_video_path), mode="r") as container:
                    streams = [stream for stream in container.streams if stream.type == "video"]
                    if len(streams) != 1:
                        raise ValueError(
                            f"{output_video_path} has {len(streams)} video streams; "
                            "expected one."
                        )
                    stream = streams[0]
                    if stream.frames != episode_length:
                        raise ValueError(
                            f"{output_video_path} has {stream.frames} frames; "
                            f"expected {episode_length}."
                        )
                    if stream.width != video_info["video.width"] or stream.height != video_info[
                        "video.height"
                    ]:
                        raise ValueError(
                            f"{output_video_path} resolution is "
                            f"{stream.width}x{stream.height}; expected "
                            f"{video_info['video.width']}x{video_info['video.height']}."
                        )
                    if stream.average_rate is None or not math.isclose(
                        float(stream.average_rate), fps, rel_tol=0.0, abs_tol=1e-9
                    ):
                        raise ValueError(
                            f"{output_video_path} does not report {fps:g} FPS."
                        )
                total_videos += 1

            total_frames += episode_length
            completed = expected_episode_index + 1
            if completed % args.log_every == 0 or completed == len(
                plan.selected_episodes
            ):
                LOGGER.info(
                    "Validated %d/%d episodes, %d frames, and %d videos",
                    completed,
                    len(plan.selected_episodes),
                    total_frames,
                    total_videos,
                )

    if total_frames != expected_info["total_frames"]:
        raise ValueError(
            f"Validated {total_frames} frames; expected "
            f"{expected_info['total_frames']}."
        )
    if total_videos != expected_info["total_videos"]:
        raise ValueError(
            f"Validated {total_videos} videos; expected "
            f"{expected_info['total_videos']}."
        )
    expected_task_ids = set(range(expected_info["total_tasks"]))
    if observed_task_ids != expected_task_ids:
        missing_task_ids = sorted(expected_task_ids - observed_task_ids)
        raise ValueError(
            "Some output tasks are never referenced by Parquet frames, for "
            f"example: {missing_task_ids[:10]}"
        )

    LOGGER.info(
        "Integrity validation passed: %d episodes, %d frames, %d tasks, %d videos",
        len(plan.selected_episodes),
        total_frames,
        len(task_texts),
        total_videos,
    )


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    args.source_root = args.source_root.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    staging_root = args.output_root.with_name(args.output_root.name + ".incomplete")
    previous_root = args.output_root.with_name(args.output_root.name + ".previous")

    if not args.source_root.is_absolute() or not args.output_root.is_absolute():
        raise ValueError("Source and output roots must be absolute paths.")
    if args.source_root == args.output_root:
        raise ValueError("Source and output roots must be different.")
    if args.source_root in args.output_root.parents:
        raise ValueError("Output root must not be inside the source dataset.")
    if args.output_root in args.source_root.parents:
        raise ValueError("Source root must not be inside the output dataset.")
    if args.log_every <= 0:
        raise ValueError("--log-every must be positive.")

    if args.output_root.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output already exists: {args.output_root}. Use --overwrite only "
            "if it is safe to replace."
        )
    if previous_root.exists():
        raise FileExistsError(
            f"Previous-output backup already exists: {previous_root}. This may "
            "be left by an interrupted publish. Inspect it before retrying so "
            "that a preserved cache is never discarded."
        )
    if staging_root.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Staging directory already exists: {staging_root}. Inspect it "
                "or use --overwrite to rebuild it."
            )
        if staging_root.is_symlink() or not staging_root.is_dir():
            raise ValueError(
                f"Refusing to remove non-directory staging path: {staging_root}"
            )
        LOGGER.warning("Removing stale staging directory: %s", staging_root)
        shutil.rmtree(staging_root)

    plan = build_conversion_plan(args)
    args.output_root.parent.mkdir(parents=True, exist_ok=True)
    staging_root.mkdir()

    try:
        output_info = convert_dataset(args, plan, staging_root)
        validate_dataset(args, plan, staging_root, output_info)
    except Exception:
        LOGGER.exception(
            "Conversion failed. The partial dataset was kept for inspection at %s",
            staging_root,
        )
        raise

    if args.output_root.exists():
        if args.output_root.is_symlink() or not args.output_root.is_dir():
            raise ValueError(
                f"Refusing to replace non-directory output path: {args.output_root}"
            )
        existing_cache = args.output_root / "cache"
        if existing_cache.exists() and (
            existing_cache.is_symlink() or not existing_cache.is_dir()
        ):
            raise ValueError(
                f"Refusing to preserve cache because it is not a regular "
                f"directory: {existing_cache}"
            )

        LOGGER.warning(
            "Replacing data/meta/videos while preserving cache unchanged: %s",
            args.output_root,
        )
        os.replace(args.output_root, previous_root)
        try:
            os.replace(staging_root, args.output_root)
            previous_cache = previous_root / "cache"
            if previous_cache.exists():
                output_cache = args.output_root / "cache"
                if output_cache.exists():
                    raise FileExistsError(
                        f"Newly staged dataset unexpectedly contains cache/: "
                        f"{output_cache}"
                    )
                os.replace(previous_cache, output_cache)
                LOGGER.info("Preserved existing cache directory: %s", output_cache)
        except Exception:
            LOGGER.exception(
                "Publishing the replacement failed. The previous output or its "
                "cache remains recoverable at %s",
                previous_root,
            )
            raise

        shutil.rmtree(previous_root)
    else:
        os.replace(staging_root, args.output_root)
    LOGGER.info("Clean dataset is ready at %s", args.output_root)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        LOGGER.error("%s: %s", type(error).__name__, error)
        sys.exit(1)
