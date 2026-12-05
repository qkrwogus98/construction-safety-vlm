# Construction Safety VLM

Training and evaluation code for construction-site safety assessment and visual grounding with Qwen3-VL. The main package derives from the historical CARE/G5 implementation; dated experiment sources are preserved under `archive/`.

## Main modules

| Module | Purpose |
|---|---|
| [data.py](src/construction_safety_vlm/data.py) | Prepare situation-region supervision while preserving the source splits |
| [rewards.py](src/construction_safety_vlm/rewards.py) | Score assessment, structure, object boxes, and situation regions |
| [credit_assignment.py](src/construction_safety_vlm/credit_assignment.py) | Remove localization contributions at generated assessment tokens |
| [assessment_loss.py](src/construction_safety_vlm/assessment_loss.py) | Build and compute the supervised assessment loss |
| [trainer.py](src/construction_safety_vlm/trainer.py) | Connect generation, rewards, loss calculation, and optimizer updates |
| [evaluation.py](src/construction_safety_vlm/evaluation.py) | Aggregate assessment and localization metrics, including parsing failures |

`modeling.py` and `_support/` provide model setup, parsing, batching, checkpoints, and the training lifecycle. `configs/` contains the main configuration, `scripts/` contains command entry points, and `provenance/` records source hashes.

## Local checks

```bash
PYTHONPATH=src python -B examples/reward_credit_demo.py
python -B tools/verify_bundle.py
python -B tests/run_canonical_checks.py
```

The demo uses synthetic rewards and token pieces. CPU tests require PyTorch and the supporting test libraries; they do not run a VLM or reproduce GPU training.

## Training

```bash
PYTHONPATH=src python scripts/prepare_data.py --help
PYTHONPATH=src python scripts/train.py --help
```

Copy `configs/main.json` to `configs/local/` and supply the external dataset, base model, Focus SFT report/config, and independent policy/reference adapters. The canonical runner requires a new matching resource profile before training. Historical checkpoint identities cannot be reused with the reorganized package. Data, model weights, and API credentials are not included.
