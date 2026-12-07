import torch.nn as nn


class Classification_Linear_Head(nn.Module):
    """Dropout + linear classifier on top of the pooled video feature.

    Args:
        num_classes (int): Number of classes.
        in_channels (int): Feature dimension of the backbone output.
        dropout_ratio (float): Dropout probability. Default: 0.5.
    """

    def __init__(self, num_classes, in_channels, dropout_ratio=0.5):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.dropout = nn.Dropout(p=dropout_ratio) if dropout_ratio != 0 else None
        self.fc_cls = nn.Linear(in_channels, num_classes)

    def forward(self, x):
        if self.dropout is not None:
            x = self.dropout(x)
        x = x.reshape(x.shape[0], -1)
        return self.fc_cls(x)
