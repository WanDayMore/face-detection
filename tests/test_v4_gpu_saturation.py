"""Phase 22.2 Unit, Smoke & Integration Tests: NVMe Scratchpad, Async S3 Mirror & GPU Batch Auto-Scaling."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from face_pipeline.cloud.aws_config import GPU_INSTANCE_SPECS
from face_pipeline.cloud.s3_sync import AsyncS3CheckpointSyncer, S3WorkspaceSyncer
from face_pipeline.dfl.presets import auto_scale_dfl_batch_size
from face_pipeline.storage.scratch import SCRATCH_DIR_ENV, resolve_scratch_root


class _MockS3:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def list_objects_v2(self, *, Bucket: str, Prefix: str = "", **_: Any) -> dict[str, Any]:
        contents = []
        for (b, k), data in sorted(self.objects.items()):
            if b == Bucket and k.startswith(Prefix):
                etag = hashlib.md5(data).hexdigest()
                contents.append({"Key": k, "Size": len(data), "ETag": f'"{etag}"'})
        return {"Contents": contents, "IsTruncated": False}

    def upload_file(self, filename: str, bucket: str, key: str) -> None:
        self.objects[(bucket, key)] = Path(filename).read_bytes()


def test_gpu_batch_auto_scaling_across_all_aws_cascade_tiers() -> None:
    # g6.2xlarge (NVIDIA L4 24GB ~23034 MiB) -> batch 12 at 256px
    assert auto_scale_dfl_batch_size(256, 8, 23034) == GPU_INSTANCE_SPECS["g6.2xlarge"].recommended_dfl_batch_256
    assert auto_scale_dfl_batch_size(256, 8, 23034) == 12

    # g6.xlarge (NVIDIA L4 24GB ~23034 MiB) -> batch 12 at 256px
    assert auto_scale_dfl_batch_size(256, 8, 23034) == GPU_INSTANCE_SPECS["g6.xlarge"].recommended_dfl_batch_256

    # g4dn.2xlarge (NVIDIA T4 16GB ~15360 MiB) -> batch 8 at 256px
    assert auto_scale_dfl_batch_size(256, 4, 15360) == GPU_INSTANCE_SPECS["g4dn.2xlarge"].recommended_dfl_batch_256
    assert auto_scale_dfl_batch_size(256, 4, 15360) == 8

    # g5.2xlarge (NVIDIA A10G 24GB ~23028 MiB) -> batch 12 at 256px
    assert auto_scale_dfl_batch_size(256, 8, 23028) == GPU_INSTANCE_SPECS["g5.2xlarge"].recommended_dfl_batch_256
    assert auto_scale_dfl_batch_size(256, 8, 23028) == 12

    # Resolution 224 scales up cleanly on 24GB L4/A10G; 320px stays safe at 8
    assert auto_scale_dfl_batch_size(224, 8, 23034) == 16
    assert auto_scale_dfl_batch_size(320, 4, 23034) == 8


def test_nvme_scratch_resolution_and_non_blocking_async_s3_checkpoint_mirror(
    tmp_path: Path, monkeypatch: Any
) -> None:
    nvme_dir = tmp_path / "mnt_nvme_scratch"
    monkeypatch.setenv(SCRATCH_DIR_ENV, str(nvme_dir))
    resolved = resolve_scratch_root(tmp_path / "workspace")
    assert resolved == nvme_dir.resolve()
    assert nvme_dir.is_dir()

    # Non-blocking async S3 checkpoint / preview / .dfm mirroring
    s3_mock = _MockS3()
    syncer = S3WorkspaceSyncer(bucket="fp-seoul-sat", s3_client=s3_mock)
    mirror = AsyncS3CheckpointSyncer(syncer)

    previews_dir = nvme_dir / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)
    (previews_dir / "step_001000.png").write_bytes(b"\x89PNGfake")
    dfm_file = nvme_dir / "model.dfm"
    dfm_file.write_bytes(b"onnx-dfm-payload")

    mirror.enqueue_dir(previews_dir, "projects/p1/training_runs/r1/previews")
    mirror.enqueue_file(dfm_file, "projects/p1/training_runs/r1/model.dfm")
    mirror.flush()
    mirror.close()

    assert ("fp-seoul-sat", "face-pipeline/projects/p1/training_runs/r1/previews/step_001000.png") in s3_mock.objects
    assert ("fp-seoul-sat", "face-pipeline/projects/p1/training_runs/r1/model.dfm") in s3_mock.objects
