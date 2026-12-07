import copy
import os

import torch
from torch.utils.data import Dataset

from .pipelines import Pipeline


class BaseVideoDataset(Dataset):
    """Reads an annotation file and applies a transform pipeline.

    Each item returns ``(imgs, one_hot_label)``.
    """

    def __init__(self, data_root, ann_file, pipeline, num_classes, test_mode=False):
        super().__init__()
        self.data_root = data_root
        self.ann_file = ann_file
        self.pipeline = Pipeline(pipeline)
        self.num_classes = num_classes
        self.test_mode = test_mode
        self.video_infos = self.load_annotations()

    def load_annotations(self):
        raise NotImplementedError

    def __len__(self):
        return len(self.video_infos)

    def __getitem__(self, idx):
        data = copy.deepcopy(self.video_infos[idx])
        onehot = torch.zeros(self.num_classes)
        onehot[data['label']] = 1.
        data['label'] = onehot
        data = self.pipeline(data)
        return data['imgs'], data['label']


class Video_dataset(BaseVideoDataset):
    """Trimmed segments of untrimmed videos (Drive&Act, IKEA-ASM).

    Annotation line: ``<video path> <start frame> <end frame> <label>``
    """

    def load_annotations(self):
        video_infos = []
        with open(self.ann_file, 'r') as f:
            for entry in f:
                if not entry.strip():
                    continue
                filename, start_frame, end_frame, label = entry.strip().split()
                video_infos.append(dict(
                    filename=os.path.join(self.data_root, filename),
                    start_frame=int(start_frame),
                    end_frame=int(end_frame),
                    label=int(label)))
        return video_infos


class Video_chunk_HRI_30_dataset(BaseVideoDataset):
    """Trimmed clips (HRI-30). Labels in the annotation file are 1-indexed.

    Annotation line: ``<video path> <label>``
    """

    def load_annotations(self):
        video_infos = []
        with open(self.ann_file, 'r') as f:
            for entry in f:
                if not entry.strip():
                    continue
                filename, label = entry.strip().split()
                video_infos.append(dict(
                    filename=os.path.join(self.data_root, filename),
                    label=int(label) - 1))
        return video_infos
