# Frozen CLIP ViT-B/16 backbone. Adapter type and layer ranges are set from the
# command line (--adapter / --placement), see utils/placement.py.
backbone_name = 'clip'
num_layers = 12
# STRAP boundary for CLIP-B (4S/8T), as reported in the paper (proxy: ViCLIP-B).
strap_boundary = 4

model = dict(
    backbone=dict(
        class_name='models.backbones.clip_strap.ViT_CLIP',
        pretrained='ViT-B/16',
        num_frames=16,
        input_resolution=224,
        patch_size=16,
        width=768,
        layers=12,
        heads=12,
        temporal_adapter='st_adapter',
        adapter_width=384,               # temporal adapter bottleneck
        adapter_kernel_size=(3, 1, 1),
        adapter_pre_attn=False,
        adapter_pre_mlp=True,
        spatial_width=64,                # spatial adapter bottleneck
        spatial_start=0, spatial_end=3,
        temporal_start=4, temporal_end=11),
    cls_head=dict(
        class_name='models.heads.Classification_Linear_Head',
        in_channels=768,
        num_classes=None,                # set by the dataset config
        dropout_ratio=0.5))
