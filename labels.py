"""The 19 Cityscapes evaluation classes, shared by Cityscapes and ACDC."""
import numpy as np

IGNORE = 255
CLASSES = (
    "road", "sidewalk", "building", "wall", "fence", "pole", "traffic light",
    "traffic sign", "vegetation", "terrain", "sky", "person", "rider", "car",
    "truck", "bus", "train", "motorcycle", "bicycle",
)
NUM_CLASSES = len(CLASSES)

# Classes a planner cannot afford to miss (proposal, Evaluation section).
SAFETY_CLASSES = ("person", "rider", "car", "traffic light", "traffic sign")

# Cityscapes labelIds -> trainIds, from cityscapesScripts helpers/labels.py.
# Every other id (void, parking, rail track, guard rail, ...) is ignored.
_ID_TO_TRAIN_ID = {
    7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5, 19: 6, 20: 7, 21: 8, 22: 9,
    23: 10, 24: 11, 25: 12, 26: 13, 27: 14, 28: 15, 31: 16, 32: 17, 33: 18,
}
ID_TO_TRAIN_ID = np.full(256, IGNORE, dtype=np.uint8)
for _id, _train_id in _ID_TO_TRAIN_ID.items():
    ID_TO_TRAIN_ID[_id] = _train_id


def to_train_ids(label_ids):
    """Map a Cityscapes *_gtFine_labelIds.png array (uint8) to trainIds."""
    return ID_TO_TRAIN_ID[label_ids]
