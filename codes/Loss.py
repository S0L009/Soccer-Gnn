import torch.nn as nn


class ResultLoss(nn.Module)
    def __init__(self, weight, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.weight = weight
        self.loss = nn.CrossEntropyLoss(
            weight=self.weight   
        )

    def forward(self, x):
        return self.loss(x)