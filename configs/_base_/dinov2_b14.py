# Frozen DINOv2-B/14 backbone. Adapter type and layer ranges are set from the
# command line (--adapter / --placement), see utils/placement.py.
backbone_name = 'dinov2'
num_layers = 12
# STRAP boundary for DINOv2-B (6S/6T), as reported in the paper (proxy: VideoMAE-B).
strap_boundary = 6

model = dict(
    backbone=dict(
        class_name='models.backbones.dinov2_strap.DINOModel',
        pretrained='facebook/dinov2-base',
        num_frames=16,
        feature_dim=768,
        input_resolution=224,
        temporal_adapter='st_adapter',
        adapter_width=384,               # temporal adapter bottleneck
        adapter_kernel_size=(3, 1, 1),
        adapter_pre_attn=False,
        adapter_pre_mlp=True,
        spatial_width=64,                # spatial adapter bottleneck
        spatial_start=0, spatial_end=5,
        temporal_start=6, temporal_end=11),
    cls_head=dict(
        class_name='models.heads.Classification_Linear_Head',
        in_channels=768,
        num_classes=None,                # set by the dataset config
        dropout_ratio=0.5))
