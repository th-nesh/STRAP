# Drive&Act (Kinect colour view, fine-grained activities, 34 classes) with a frozen CLIP ViT-B/16 backbone.
_base_ = ['../_base_/clip_b16.py']

dataset_name = 'Drive_and_Act'
num_classes = 34
model = dict(cls_head=dict(num_classes=num_classes))

# ---------------------------------------------------------------- data
dataset_type = 'datasets.Video_dataset'
data_root = 'data/drive_and_act'
split = 'split_0'
ann_file_train = f'{data_root}/kinect_color/{split}/train_annotations.txt'
ann_file_val = f'{data_root}/kinect_color/{split}/val_annotations.txt'
ann_file_test = f'{data_root}/kinect_color/{split}/test_annotations.txt'

img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_bgr=False)
train_pipeline = [
    dict(class_name='datasets.pipelines.preprocessing.DecordInit'),
    dict(class_name='datasets.pipelines.preprocessing.SampleFrames_start_end', clip_len=16, frame_interval=2, num_clips=1),
    dict(class_name='datasets.pipelines.preprocessing.DecordDecode'),
    dict(class_name='datasets.pipelines.augmentations.Resize', scale=(-1, 256)),
    dict(class_name='datasets.pipelines.augmentations.RandomResizedCrop'),
    dict(class_name='datasets.pipelines.augmentations.Resize', scale=(224, 224), keep_ratio=False),
    dict(class_name='datasets.pipelines.augmentations.Flip', flip_ratio=0.5),
    dict(class_name='datasets.pipelines.augmentations.Normalize', **img_norm_cfg),
    dict(class_name='datasets.pipelines.preprocessing.FormatShape', input_format='NCTHW'),
    dict(class_name='datasets.pipelines.preprocessing.Collect', keys=['imgs', 'label'], meta_keys=[]),
    dict(class_name='datasets.pipelines.preprocessing.ToTensor', keys=['imgs', 'label']),
]
# Note: as in the experiments of the paper, the validation pipeline keeps the
# random crop / flip of the training pipeline.
val_pipeline = [
    dict(class_name='datasets.pipelines.preprocessing.DecordInit'),
    dict(class_name='datasets.pipelines.preprocessing.SampleFrames_start_end', clip_len=16, frame_interval=2, num_clips=1, test_mode=True),
    dict(class_name='datasets.pipelines.preprocessing.DecordDecode'),
    dict(class_name='datasets.pipelines.augmentations.Resize', scale=(-1, 256)),
    dict(class_name='datasets.pipelines.augmentations.RandomResizedCrop'),
    dict(class_name='datasets.pipelines.augmentations.Resize', scale=(224, 224), keep_ratio=False),
    dict(class_name='datasets.pipelines.augmentations.Flip', flip_ratio=0.5),
    dict(class_name='datasets.pipelines.augmentations.Normalize', **img_norm_cfg),
    dict(class_name='datasets.pipelines.preprocessing.FormatShape', input_format='NCTHW'),
    dict(class_name='datasets.pipelines.preprocessing.Collect', keys=['imgs', 'label'], meta_keys=[]),
    dict(class_name='datasets.pipelines.preprocessing.ToTensor', keys=['imgs']),
]
test_pipeline = [
    dict(class_name='datasets.pipelines.preprocessing.DecordInit'),
    dict(class_name='datasets.pipelines.preprocessing.SampleFrames_start_end', clip_len=16, frame_interval=2, num_clips=3, test_mode=True),
    dict(class_name='datasets.pipelines.preprocessing.DecordDecode'),
    dict(class_name='datasets.pipelines.augmentations.Resize', scale=(-1, 256)),
    dict(class_name='datasets.pipelines.augmentations.Resize', scale=(224, 224), keep_ratio=False),
    dict(class_name='datasets.pipelines.augmentations.Flip', flip_ratio=0),
    dict(class_name='datasets.pipelines.augmentations.Normalize', **img_norm_cfg),
    dict(class_name='datasets.pipelines.preprocessing.FormatShape', input_format='NCTHW'),
    dict(class_name='datasets.pipelines.preprocessing.Collect', keys=['imgs', 'label'], meta_keys=[]),
    dict(class_name='datasets.pipelines.preprocessing.ToTensor', keys=['imgs']),
]
data = dict(
    videos_per_gpu=8,
    workers_per_gpu=8,
    val_dataloader=dict(videos_per_gpu=8, workers_per_gpu=8),
    test_dataloader=dict(videos_per_gpu=8, workers_per_gpu=8),
    train=dict(class_name=dataset_type, data_root=data_root, ann_file=ann_file_train,
               num_classes=num_classes, pipeline=train_pipeline),
    val=dict(class_name=dataset_type, data_root=data_root, ann_file=ann_file_val,
             num_classes=num_classes, pipeline=val_pipeline),
    test=dict(class_name=dataset_type, data_root=data_root, ann_file=ann_file_test,
              num_classes=num_classes, pipeline=test_pipeline))

# ---------------------------------------------------------------- optimisation
loss = dict(class_name='torch.nn.CrossEntropyLoss', label_smoothing=0.1)
optimizer = dict(
    class_name='torch.optim.AdamW', lr=5e-4, betas=(0.9, 0.999), weight_decay=0.05,
    paramwise_cfg=dict(custom_keys={
        'class_embedding': dict(decay_mult=0.),
        'positional_embedding': dict(decay_mult=0.),
        'ln_pre': dict(decay_mult=0.),
        'ln_post': dict(decay_mult=0.)}))
# linear warm-up, then cosine decay to eta_min (updated every iteration)
warmup_epochs = 1
total_epochs = 60
eta_min = 5e-6
