from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf


MANIFEST_NAME = "manifest.json"


def _replace_file(src: Path, dst: Path) -> None:
    try:
        os.replace(src, dst)
    except OSError:
        if dst.exists():
            dst.unlink()
        os.rename(src, dst)


def to_plain_dict(value: Any) -> Any:
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {str(k): to_plain_dict(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain_dict(v) for v in value]
    return value


def metadata_key(metadata: dict[str, Any]) -> str:
    payload = json.dumps(
        to_plain_dict(metadata),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_manifest(cache_dir: str | Path) -> dict[str, Any]:
    manifest_path = Path(cache_dir) / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing latent cache manifest: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def write_manifest(
    cache_dir: str | Path,
    *,
    metadata: dict[str, Any],
    num_samples: int,
    latent_shape: tuple[int, ...],
    shard_size: int,
    dtype: str,
) -> dict[str, Any]:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format": "wam_video_latent_cache_v1",
        "metadata": to_plain_dict(metadata),
        "metadata_key": metadata_key(metadata),
        "num_samples": int(num_samples),
        "latent_shape": [int(x) for x in latent_shape],
        "shard_size": int(shard_size),
        "num_shards": int(math.ceil(num_samples / shard_size)),
        "dtype": str(dtype),
    }
    tmp_path = cache_dir / f".{MANIFEST_NAME}.tmp"
    tmp_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _replace_file(tmp_path, cache_dir / MANIFEST_NAME)
    return manifest


def validate_manifest(
    manifest: dict[str, Any],
    *,
    expected_metadata: dict[str, Any] | None = None,
) -> None:
    if manifest.get("format") != "wam_video_latent_cache_v1":
        raise ValueError(f"Unsupported latent cache format: {manifest.get('format')}")
    manifest_key = manifest.get("metadata_key")
    if not manifest_key:
        raise ValueError("Latent cache manifest is missing `metadata_key`.")
    if metadata_key(manifest.get("metadata", {})) != manifest_key:
        raise ValueError("Latent cache manifest metadata does not match its metadata_key.")
    if expected_metadata is not None:
        expected_key = metadata_key(expected_metadata)
        if manifest_key != expected_key:
            raise ValueError(
                "Latent cache metadata key mismatch: "
                f"manifest={manifest_key}, expected={expected_key}."
            )


class VideoLatentCacheReader:
    def __init__(
        self,
        cache_dir: str | Path,
        *,
        expected_metadata: dict[str, Any] | None = None,
        verify_complete: bool = True,
        filesystem: str = "posix",
    ):
        self.cache_dir = Path(cache_dir)
        self.filesystem = str(filesystem)
        if self.filesystem not in {"posix", "hdfs"}:
            raise ValueError(f"Unsupported latent cache filesystem: {self.filesystem}")
        self.manifest = load_manifest(self.cache_dir)
        validate_manifest(self.manifest, expected_metadata=expected_metadata)

        self.num_samples = int(self.manifest["num_samples"])
        self.latent_shape = tuple(int(x) for x in self.manifest["latent_shape"])
        self.shard_size = int(self.manifest["shard_size"])
        self.num_shards = int(self.manifest["num_shards"])
        self.dtype = str(self.manifest["dtype"])
        if self.dtype not in {"bf16", "fp32"}:
            raise ValueError(f"Unsupported latent cache dtype: {self.dtype}")

        self._bytes_per_elem = 2 if self.dtype == "bf16" else 4
        self._numel_per_sample = math.prod(self.latent_shape)
        self._bytes_per_sample = self._numel_per_sample * self._bytes_per_elem
        self._fds: dict[int, int] = {}
        self._files: dict[int, Any] = {}

        if verify_complete:
            self._verify_complete()

    def _shard_path(self, shard_idx: int) -> Path:
        return self.cache_dir / f"shard_{shard_idx:06d}.latents.{self.dtype}.bin"

    def _done_path(self, shard_idx: int) -> Path:
        return self.cache_dir / f"shard_{shard_idx:06d}.done.json"

    def _expected_shard_count(self, shard_idx: int) -> int:
        start = shard_idx * self.shard_size
        end = min(start + self.shard_size, self.num_samples)
        return max(0, end - start)

    def _verify_complete(self) -> None:
        expected_metadata_key = str(self.manifest["metadata_key"])
        for shard_idx in range(self.num_shards):
            shard_path = self._shard_path(shard_idx)
            done_path = self._done_path(shard_idx)
            if not shard_path.is_file():
                raise FileNotFoundError(f"Missing latent cache shard: {shard_path}")
            if not done_path.is_file():
                raise FileNotFoundError(f"Missing latent cache done marker: {done_path}")
            try:
                done = json.loads(done_path.read_text(encoding="utf-8"))
                done_metadata_key = str(done["metadata_key"])
            except json.JSONDecodeError as err:
                raise ValueError(f"Invalid latent cache done marker JSON: {done_path}") from err
            except KeyError as err:
                raise ValueError(f"Latent cache done marker is missing metadata_key: {done_path}") from err
            if done_metadata_key != expected_metadata_key:
                raise ValueError(
                    f"Latent cache done marker metadata_key mismatch for {done_path}: "
                    f"expected {expected_metadata_key}, got {done_metadata_key}."
                )
            expected_bytes = self._expected_shard_count(shard_idx) * self._bytes_per_sample
            actual_bytes = shard_path.stat().st_size
            if actual_bytes != expected_bytes:
                raise ValueError(
                    f"Latent cache shard size mismatch for {shard_path}: "
                    f"expected {expected_bytes} bytes, got {actual_bytes}."
                )

    def _open_shard(self, shard_idx: int) -> int:
        fd = self._fds.get(shard_idx)
        if fd is None:
            fd = os.open(self._shard_path(shard_idx), os.O_RDONLY)
            self._fds[shard_idx] = fd
        return fd

    def _open_shard_file(self, shard_idx: int):
        file = self._files.get(shard_idx)
        if file is None:
            file = open(self._shard_path(shard_idx), "rb")
            self._files[shard_idx] = file
        return file

    def get(self, sample_idx: int) -> torch.Tensor:
        sample_idx = int(sample_idx)
        if sample_idx < 0 or sample_idx >= self.num_samples:
            raise IndexError(f"Latent cache sample index {sample_idx} out of range [0, {self.num_samples}).")
        shard_idx = sample_idx // self.shard_size
        offset_in_shard = sample_idx % self.shard_size
        byte_offset = offset_in_shard * self._bytes_per_sample
        if self.filesystem == "hdfs":
            file = self._open_shard_file(shard_idx)
            file.seek(byte_offset)
            raw = file.read(self._bytes_per_sample)
        else:
            fd = self._open_shard(shard_idx)
            raw = os.pread(fd, self._bytes_per_sample, byte_offset)
        if len(raw) != self._bytes_per_sample:
            raise IOError(
                f"Short read from latent cache shard {shard_idx}: "
                f"expected {self._bytes_per_sample} bytes, got {len(raw)}."
            )
        buffer = bytearray(raw)
        if self.dtype == "bf16":
            tensor = torch.frombuffer(buffer, dtype=torch.uint16).view(torch.bfloat16)
        else:
            tensor = torch.frombuffer(buffer, dtype=torch.float32)
        return tensor.reshape(self.latent_shape)

    def close(self) -> None:
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()
        for file in self._files.values():
            file.close()
        self._files.clear()

    def __del__(self):
        self.close()


class VideoLatentCacheWriter:
    def __init__(
        self,
        cache_dir: str | Path,
        *,
        num_samples: int,
        latent_shape: tuple[int, ...],
        shard_size: int,
        dtype: str,
        filesystem: str = "posix",
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.filesystem = str(filesystem)
        if self.filesystem not in {"posix", "hdfs"}:
            raise ValueError(f"Unsupported latent cache filesystem: {self.filesystem}")
        self.num_samples = int(num_samples)
        self.latent_shape = tuple(int(x) for x in latent_shape)
        self.shard_size = int(shard_size)
        self.dtype = str(dtype)
        if self.dtype not in {"bf16", "fp32"}:
            raise ValueError(f"Unsupported latent cache dtype: {self.dtype}")
        self.num_shards = int(math.ceil(num_samples / shard_size))
        self._bytes_per_elem = 2 if self.dtype == "bf16" else 4
        self._numel_per_sample = math.prod(self.latent_shape)
        self._bytes_per_sample = self._numel_per_sample * self._bytes_per_elem
        self._fds: dict[int, int] = {}
        self._files: dict[int, Any] = {}
        self._next_sample_idx: dict[int, int] = {}

    def shard_path(self, shard_idx: int) -> Path:
        return self.cache_dir / f"shard_{shard_idx:06d}.latents.{self.dtype}.bin"

    def done_path(self, shard_idx: int) -> Path:
        return self.cache_dir / f"shard_{shard_idx:06d}.done.json"

    def shard_bounds(self, shard_idx: int) -> tuple[int, int]:
        start = shard_idx * self.shard_size
        end = min(start + self.shard_size, self.num_samples)
        return start, end


    def _expected_shard_bytes(self, shard_idx: int) -> int:
        start, end = self.shard_bounds(shard_idx)
        return (end - start) * self._bytes_per_sample

    def ensure_shard(self, shard_idx: int) -> None:
        shard_path = self.shard_path(shard_idx)
        expected_bytes = self._expected_shard_bytes(shard_idx)
        if shard_path.exists() and shard_path.stat().st_size == expected_bytes:
            return
        shard_path.parent.mkdir(parents=True, exist_ok=True)
        done_path = self.done_path(shard_idx)
        if done_path.exists():
            done_path.unlink()
        fd = os.open(shard_path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            os.ftruncate(fd, expected_bytes)
        finally:
            os.close(fd)

    def _open_shard(self, shard_idx: int) -> int:
        fd = self._fds.get(shard_idx)
        if fd is None:
            self.ensure_shard(shard_idx)
            fd = os.open(self.shard_path(shard_idx), os.O_RDWR)
            self._fds[shard_idx] = fd
        return fd

    def _open_shard_file(self, shard_idx: int):
        file = self._files.get(shard_idx)
        if file is None:
            shard_path = self.shard_path(shard_idx)
            shard_path.parent.mkdir(parents=True, exist_ok=True)
            done_path = self.done_path(shard_idx)
            if done_path.exists():
                done_path.unlink()
            file = open(shard_path, "wb")
            self._files[shard_idx] = file
            self._next_sample_idx[shard_idx] = self.shard_bounds(shard_idx)[0]
        return file

    def write(self, sample_idx: int, latent: torch.Tensor) -> None:
        sample_idx = int(sample_idx)
        if sample_idx < 0 or sample_idx >= self.num_samples:
            raise IndexError(f"Latent cache sample index {sample_idx} out of range [0, {self.num_samples}).")
        if tuple(latent.shape) != self.latent_shape:
            raise ValueError(f"Latent shape mismatch: expected {self.latent_shape}, got {tuple(latent.shape)}.")

        shard_idx = sample_idx // self.shard_size
        offset_in_shard = sample_idx % self.shard_size
        if self.dtype == "bf16":
            encoded = latent.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().view(torch.uint16)
        else:
            encoded = latent.detach().to(device="cpu", dtype=torch.float32).contiguous()
        data = encoded.numpy().tobytes(order="C")
        if len(data) != self._bytes_per_sample:
            raise ValueError(f"Encoded latent byte size mismatch: got {len(data)}, expected {self._bytes_per_sample}.")
        if self.filesystem == "hdfs":
            next_sample_idx = self._next_sample_idx.get(shard_idx, self.shard_bounds(shard_idx)[0])
            if sample_idx != next_sample_idx:
                raise ValueError(
                    f"HDFS latent cache writes must be sequential within a shard: "
                    f"expected sample {next_sample_idx}, got {sample_idx}."
                )
            file = self._open_shard_file(shard_idx)
            file.write(data)
            self._next_sample_idx[shard_idx] = sample_idx + 1
        else:
            fd = self._open_shard(shard_idx)
            byte_offset = offset_in_shard * self._bytes_per_sample
            written = os.pwrite(fd, data, byte_offset)
            if written != self._bytes_per_sample:
                raise IOError(f"Short write to latent cache shard {shard_idx}: wrote {written} bytes.")

    def mark_shard_done(self, shard_idx: int, *, metadata_key_value: str) -> None:
        fd = self._fds.pop(shard_idx, None)
        if fd is not None:
            os.fsync(fd)
            os.close(fd)
        file = self._files.pop(shard_idx, None)
        if file is not None:
            file.flush()
            file.close()
        self._next_sample_idx.pop(shard_idx, None)
        actual_bytes = self.shard_path(shard_idx).stat().st_size
        expected_bytes = self._expected_shard_bytes(shard_idx)
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"Latent cache shard size mismatch for {self.shard_path(shard_idx)}: "
                f"expected {expected_bytes} bytes, got {actual_bytes}."
            )
        start, end = self.shard_bounds(shard_idx)
        payload = {
            "shard_idx": int(shard_idx),
            "start": int(start),
            "end": int(end),
            "dtype": self.dtype,
            "metadata_key": metadata_key_value,
        }
        tmp_path = self.done_path(shard_idx).with_suffix(".done.json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _replace_file(tmp_path, self.done_path(shard_idx))

    def close(self) -> None:
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()
        for file in self._files.values():
            file.close()
        self._files.clear()
        self._next_sample_idx.clear()

    def __del__(self):
        self.close()
