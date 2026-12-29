"""OpenWebText data loading powered by Google Grain for Pathways on Cloud."""

from __future__ import annotations

import logging
import os

import grain.python as grain
import numpy as np

logger = logging.getLogger(__name__)


def _download_gcs_blob(gcs_uri: str, dest_path: str) -> None:
  """Downloads a single gs://bucket/path object to dest_path if missing."""
  if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
    logger.info("Using cached local dataset file: %s", dest_path)
    return

  if not gcs_uri.startswith("gs://"):
    raise ValueError(f"Expected gs:// URI, got {gcs_uri!r}")

  from google.cloud import storage

  without_scheme = gcs_uri[len("gs://") :]
  bucket_name, blob_path = without_scheme.split("/", 1)
  os.makedirs(os.path.dirname(dest_path), exist_ok=True)
  tmp_path = dest_path + ".downloading"

  logger.info("Downloading %s -> %s ...", gcs_uri, dest_path)
  client = storage.Client()
  client.bucket(bucket_name).blob(blob_path).download_to_filename(tmp_path)
  os.replace(tmp_path, dest_path)
  size_mb = os.path.getsize(dest_path) / (1024 * 1024)
  logger.info("Downloaded %s (%.1f MiB).", dest_path, size_mb)


def ensure_openwebtext_files(
    data_dir: str, gcs_data_prefix: str = ""
) -> tuple[str, str]:
  """Ensures train.bin and val.bin exist locally, downloading from GCS if set."""
  train_path = os.path.join(data_dir, "train.bin")
  val_path = os.path.join(data_dir, "val.bin")

  if gcs_data_prefix:
    prefix = gcs_data_prefix.rstrip("/")
    _download_gcs_blob(f"{prefix}/train.bin", train_path)
    _download_gcs_blob(f"{prefix}/val.bin", val_path)

  for path in (train_path, val_path):
    if not os.path.exists(path):
      raise FileNotFoundError(
          f"Dataset file not found: {path}. Run scripts/prepare_data.sh to"
          " stage OpenWebText to GCS or pass --data-mode=synthetic."
      )
  return train_path, val_path


class OpenWebTextDataSource(grain.RandomAccessDataSource):
  """Grain RandomAccessDataSource over a uint16 token binary file (train.bin/val.bin).

  Splits the flat token stream into non-overlapping sequences of length `seqlen`
  and opens `np.memmap` lazily inside each worker process so pickling across
  Grain worker processes stays lightweight.
  """

  def __init__(self, file_path: str, seqlen: int):
    self.file_path = file_path
    self.seqlen = seqlen
    num_tokens = os.path.getsize(file_path) // np.dtype(np.uint16).itemsize
    self._num_records = max(0, (num_tokens - 1) // seqlen)
    self._memmap: np.memmap | None = None

  def _get_memmap(self) -> np.memmap:
    if self._memmap is None:
      self._memmap = np.memmap(self.file_path, dtype=np.uint16, mode="r")
    return self._memmap

  def __getstate__(self) -> dict[str, object]:
    # Never pickle the open memmap handle across Grain worker processes.
    state = self.__dict__.copy()
    state["_memmap"] = None
    return state

  def __len__(self) -> int:
    return self._num_records

  def __getitem__(self, record_key: int) -> tuple[np.ndarray, np.ndarray]:
    data = self._get_memmap()
    start = int(record_key) * self.seqlen
    chunk = np.asarray(data[start : start + self.seqlen + 1], dtype=np.int32)
    return chunk[:-1], chunk[1:]


class SyntheticTokenDataSource(grain.RandomAccessDataSource):
  """Deterministic synthetic token source for unit tests and smoke tests."""

  def __init__(
      self,
      seqlen: int,
      vocab_size: int = 50257,
      num_records: int = 100_000,
      seed: int = 0,
  ):
    self.seqlen = seqlen
    self.vocab_size = vocab_size
    self.num_records = num_records
    self.seed = seed

  def __len__(self) -> int:
    return self.num_records

  def __getitem__(self, record_key: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(self.seed + int(record_key))
    chunk = rng.integers(
        0, self.vocab_size, size=(self.seqlen + 1,), dtype=np.int32
    )
    return chunk[:-1], chunk[1:]


def create_grain_dataloader(
    data_source: grain.RandomAccessDataSource,
    *,
    batch_size: int,
    seed: int = 0,
    shuffle: bool = True,
    num_epochs: int | None = None,
    worker_count: int = 4,
    read_threads: int = 4,
    prefetch_buffer_size: int = 8,
) -> grain.DataLoader:
  """Builds a Google Grain DataLoader configured for Pathways on Cloud.

  Note: Per the Pathways porting guide, `worker_count` is passed explicitly
  rather than derived from `os.cpu_count()`, and `/dev/shm` is mounted as
  memory-backed storage in the JobSet manifest.
  """
  sampler = grain.IndexSampler(
      num_records=len(data_source),
      num_epochs=num_epochs,
      shard_options=grain.NoSharding(),
      shuffle=shuffle,
      seed=seed,
  )
  return grain.DataLoader(
      data_source=data_source,
      sampler=sampler,
      operations=[grain.Batch(batch_size=batch_size, drop_remainder=True)],
      worker_count=worker_count,
      read_options=grain.ReadOptions(
          num_threads=read_threads,
          prefetch_buffer_size=prefetch_buffer_size,
      ),
  )


def create_dataloaders(
    *,
    mode: str,
    seqlen: int,
    batch_size: int,
    vocab_size: int = 50257,
    data_dir: str = "/tmp/openwebtext",
    gcs_data_prefix: str = "",
    seed: int = 0,
    worker_count: int = 4,
    read_threads: int = 4,
    prefetch_buffer_size: int = 8,
) -> tuple[grain.DataLoader, grain.DataLoader]:
  """Creates Grain train and validation DataLoaders."""
  if mode == "openwebtext":
    train_path, val_path = ensure_openwebtext_files(data_dir, gcs_data_prefix)
    train_source: grain.RandomAccessDataSource = OpenWebTextDataSource(
        train_path, seqlen
    )
    val_source: grain.RandomAccessDataSource = OpenWebTextDataSource(
        val_path, seqlen
    )
    logger.info(
        "Loaded OpenWebText via Grain: train=%d seqs, val=%d seqs (seqlen=%d)",
        len(train_source),
        len(val_source),
        seqlen,
    )
  elif mode == "synthetic":
    train_source = SyntheticTokenDataSource(
        seqlen=seqlen, vocab_size=vocab_size, seed=seed
    )
    val_source = SyntheticTokenDataSource(
        seqlen=seqlen, vocab_size=vocab_size, seed=seed + 10_000_000
    )
    logger.info(
        "Using synthetic Grain dataset (seqlen=%d, vocab_size=%d).",
        seqlen,
        vocab_size,
    )
  else:
    raise ValueError(f"Unsupported data_mode: {mode!r}")

  train_loader = create_grain_dataloader(
      train_source,
      batch_size=batch_size,
      seed=seed,
      shuffle=True,
      num_epochs=None,
      worker_count=worker_count,
      read_threads=read_threads,
      prefetch_buffer_size=prefetch_buffer_size,
  )
  # Validation only runs periodically for a handful of batches, so worker_count=0
  # avoids spawning extra background processes.
  val_loader = create_grain_dataloader(
      val_source,
      batch_size=batch_size,
      seed=seed + 1,
      shuffle=True,
      num_epochs=None,
      worker_count=0,
      read_threads=2,
      prefetch_buffer_size=4,
  )
  return train_loader, val_loader
