import torch.nn as nn

from utils.utils_misc import construct_class_by_name


class Build_Model(nn.Module):
    """Video classifier = backbone (with adapters) + classification head.

    Both parts are built from config dicts whose ``class_name`` is the import
    path of the class to construct.
    """

    def __init__(self, backbone, cls_head):
        super().__init__()
        self.backbone = construct_class_by_name(**backbone)
        self.cls_head = construct_class_by_name(**cls_head)

    def forward(self, imgs):
        return self.cls_head(self.backbone(imgs))
