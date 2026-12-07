# drone-sensor-pipeline

End-to-end ML data engineering pipeline for the VisDrone2019-DET dataset.
Ingests drone imagery and bounding box annotations, generates synthetic GPS/IMU sensor logs,
temporally aligns frames to sensor readings, curates frames by quality and uniqueness,
and writes versioned WebDataset shards ready for distributed model training.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1.2-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?style=flat-square&logo=docker&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-tracked-945DD6?style=flat-square&logo=dvc&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22c55e?style=flat-square)

---

## Pipeline Overview

```
VisDrone2019-DET (raw)
        |
        v
  1. Ingestion          Load images, parse annotations, generate synthetic GPS/IMU log
        |
        v
  2. Temporal Alignment Match each frame to its nearest sensor reading (O(log n) bisect)
        |
        v
  3. Curation           Drop empty scenes, blurry frames, near-duplicate images
        |
        v
  4. WebDataset Sharding Pack curated frames into reproducible .tar shards + shard index
        |
        v
  5. DataLoader Benchmark Verify throughput with a PyTorch WebLoader (samples/sec)
        |
        v
  Sharded WebDataset Archives  (plugs directly into any PyTorch training loop)
```

Each stage reads from and writes to `data/processed/`, so stages can be run independently
or replayed via DVC without re-running the whole pipeline.

---

## Features

**Data quality**
- Drops unannotated (empty-scene) frames
- Laplacian-variance blur detection with configurable threshold
- Perceptual hash deduplication to remove near-identical frames

**Sensor fusion**
- Synthetic GPS/IMU log generation (realistic drone flight simulation at 50 Hz)
- O(log n) binary-search temporal alignment; configurable max-gap tolerance
- GPS/IMU fields (lat, lon, alt, roll, pitch, yaw) embedded in every shard sample

**Engineering**
- WebDataset `.tar` shards with a `shard_index.json` manifest for reproducibility
- Each sample pairs a `.jpg` with a `.json` containing full metadata and annotations
- DVC pipeline for stage-level caching and reproducibility
- Fully containerised with per-stage Docker Compose services
- pytest test suite covering ingestion, alignment, and curation logic

---

## Repository Structure

```
drone-sensor-pipeline/
|-- src/
|   |-- ingestion/
|   |   |-- visdrone_loader.py      Load images and parse VisDrone annotations
|   |   |-- sensor_generator.py     Generate synthetic GPS/IMU sensor log
|   |   `-- sharder.py              Pack curated frames into WebDataset .tar shards
|   |-- alignment/
|   |   `-- temporal_aligner.py     Binary-search image-to-sensor temporal alignment
|   |-- curation/
|   |   `-- curator.py              Blur detection, deduplication, empty-frame filter
|   `-- dataloader/
|       `-- drone_dataloader.py     PyTorch WebLoader with throughput benchmark
|-- scripts/
|   |-- run_ingestion.py            Step 1
|   |-- run_alignment.py            Step 2
|   |-- run_curation.py             Step 3
|   |-- run_sharding.py             Step 4
|   `-- run_dataloader_benchmark.py Step 5
|-- tests/
|   |-- test_ingestion.py
|   |-- test_alignment.py
|   `-- test_curation.py
|-- data/                           Not tracked by git; mount as a volume in Docker
|   |-- raw/visdrone/               Place downloaded VisDrone splits here
|   |-- processed/                  Auto-created by pipeline stages
|   `-- sharded/                    Auto-created by sharding stage
|-- Dockerfile
|-- docker-compose.yml
|-- dvc.yaml
|-- requirements.txt
`-- README.md
```

---

## Quickstart

### Prerequisites

- Python 3.11+ or Docker
- VisDrone2019-DET dataset downloaded locally
  ([official download](https://github.com/VisDrone/VisDrone-Dataset))

### With Docker (recommended)

Build once, run any stage independently:

```bash
git clone https://github.com/Nawfal-AI/drone-sensor-pipeline.git
cd drone-sensor-pipeline

# Place VisDrone data
mkdir -p data/raw/visdrone
cp -r /path/to/VisDrone2019-DET-val data/raw/visdrone/

# Build the shared image
docker compose build pipeline

# Run the full pipeline end-to-end
docker compose run pipeline

# Or run individual stages
docker compose run ingestion
docker compose run alignment
docker compose run curation
docker compose run sharding
docker compose run benchmark
docker compose run tests
```

### Without Docker

```bash
git clone https://github.com/Nawfal-AI/drone-sensor-pipeline.git
cd drone-sensor-pipeline

python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Run each stage in order
python scripts/run_ingestion.py --split val
python scripts/run_alignment.py
python scripts/run_curation.py --blur-threshold 80
python scripts/run_sharding.py --shard-size 200
python scripts/run_dataloader_benchmark.py --num-workers 4 --num-batches 20

# Run tests
pytest tests/ -v
```

### With DVC

```bash
dvc repro          # Run only stages whose inputs have changed
dvc dag            # Visualise the pipeline DAG
```

---

## Configuration

All scripts accept CLI flags. Key options:

| Script | Flag | Default | Description |
|---|---|---|---|
| `run_ingestion.py` | `--split` | `val` | Dataset split (`val` or `test-dev`) |
| `run_ingestion.py` | `--fps-equiv` | `30.0` | Assumed frame rate for timestamp generation |
| `run_ingestion.py` | `--sensor-hz` | `50.0` | Sensor log sample rate (Hz) |
| `run_alignment.py` | `--max-gap-ms` | `1000.0` | Max allowed image-to-sensor gap (ms) |
| `run_curation.py` | `--blur-threshold` | `80.0` | Laplacian variance cutoff; lower = more permissive |
| `run_curation.py` | `--sim-threshold` | `8` | Perceptual hash Hamming distance cutoff |
| `run_sharding.py` | `--shard-size` | `200` | Images per shard |
| `run_dataloader_benchmark.py` | `--num-workers` | `4` | DataLoader worker processes |
| `run_dataloader_benchmark.py` | `--num-batches` | `20` | Batches to time |

---

## Dataset

VisDrone2019-DET is a large-scale drone-captured object detection benchmark collected
across 14 cities in China under varied weather, lighting, and density conditions.

| Split | Images | Bounding Boxes |
|---|---|---|
| Train | 6,471 | ~343,000 |
| Val | 548 | ~37,000 |
| Test-dev | 1,610 | ~74,000 |

Object categories: pedestrian, person, car, van, bus, truck, motor, bicycle, awning-tricycle, tricycle.

> This pipeline currently supports the `val` and `test-dev` splits.
> The `train` split can be added by extending `SPLIT_DIRS` in `run_ingestion.py`.

---

## Output Format

Each shard is a standard WebDataset `.tar` archive. Every sample inside contains:

- `<key>.jpg` : the drone frame
- `<key>.json` : metadata with the following fields

```json
{
  "image_id": "0000001_00000_d_0000001",
  "timestamp_ms": 33.333,
  "width": 1920,
  "height": 1080,
  "num_objects": 12,
  "annotations": [
    {"bbox": [x, y, w, h], "category_id": 3, "category_name": "car", "truncation": 0, "occlusion": 1}
  ],
  "lat": 39.9043,
  "lon": 116.4075,
  "alt": 81.4,
  "roll": -0.3,
  "pitch": -2.1,
  "yaw": 90.2,
  "alignment_gap_ms": 4.2,
  "laplacian_var": 143.7
}
```

A `shard_index.json` file is written alongside the shards listing each shard's path,
sample count, and image IDs for quick inspection without opening archives.

---

## Using the DataLoader

```python
from src.dataloader.drone_dataloader import build_dataloader

loader = build_dataloader(
    shard_dir="data/sharded",
    batch_size=16,
    num_workers=4,
    split="train",
)

for images, metas in loader:
    # images: torch.Tensor [B, 3, 640, 640]  (ImageNet-normalised)
    # metas:  list of dicts with annotations and GPS/IMU fields
    pass
```

---

## Tests

```bash
pytest tests/ -v
```

The test suite covers:

- Sensor log generation (length, field presence, altitude bounds, timestamp ordering)
- Annotation parsing (category filtering, zero-area rejection, multi-object parsing)
- Temporal alignment (exact match, nearest-neighbour, gap rejection)
- Curation utilities (blur scoring, perceptual hash duplicate detection)

---

## License

MIT License. See [LICENSE](LICENSE) for details.
