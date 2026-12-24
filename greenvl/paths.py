"""Filesystem layout. Data lives next to this folder in ../Datasets unless GREENVL_DATA overrides it."""
import os
from pathlib import Path

IMPL_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = IMPL_ROOT.parent

DATA_ROOT = Path(os.environ.get("GREENVL_DATA", PROJECT_ROOT / "Datasets"))
PROCESSED = DATA_ROOT / "processed"
FEATURES = DATA_ROOT / "features"
RESULTS = Path(os.environ.get("GREENVL_RESULTS", IMPL_ROOT / "results"))

COCO_IMAGES = DATA_ROOT / "coco" / "images"
FLICKR8K_IMAGES = DATA_ROOT / "flickr8k" / "Flicker8k_Dataset"
VIZWIZ_IMAGES = DATA_ROOT / "vizwiz" / "images" / "val"


def rel(path):
    """A path as the result files record it: relative to this repository, so they hold no home folder."""
    return os.path.relpath(path, IMPL_ROOT)


# The trained model that steps 7-11 measure and analyse (08-14, colab/make_bundle.py; each script takes --run and
# --checkpoint to override). Until 10 Dec 2026: coco_ViT-L-14_lora8_lr1e-3_s0 / epoch_02.pt (3 epochs, constant
# learning rate). Since then: that run continued for 2 epochs with the learning rate decaying linearly to zero
# (03_train.py --schedule cooldown; results/reference/coco_ViT-L-14_lora8_lr1e-3_s0_cooldown5.md), selected on
# Karpathy val. The earlier model's results stay in their own folders (<run>/epoch_02).
REFERENCE_RUN = "coco_ViT-L-14_lora8_lr1e-3_s0_cooldown5"
REFERENCE_CHECKPOINT = "epoch_04.pt"
