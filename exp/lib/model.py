import torch
from torchaudio.models import Conformer

class CustomModel(torch.nn.Module):
    def __init__(
            self, 
            in_dim: int, # D
            num_classes: int, # C
            hid_dim: int, # E
            num_layer: int, 
            ) -> None:
        super(CustomModel, self).__init__()

        # In
        self.linear1 = torch.nn.Linear(in_dim, hid_dim)

        """
        self.linear1 = torch.nn.Sequential([
            torch.nn.Linear(in_dim, hid_dim),
            torch.nn.LayerNorm(hid_dim),
            torch.nn.ReLU()
        ])
        """

        # (1, 1, E)
        self.class_token = torch.nn.Parameter(
            torch.zeros(1, 1, hid_dim)
        )

        # Backbone
        self.backbone = Conformer(
            input_dim=hid_dim,
            num_heads=4,
            ffn_dim=hid_dim*2,
            num_layers=num_layer,
            depthwise_conv_kernel_size=31,
            use_group_norm=True,
            convolution_first=True,
        )

        # Out
        self.linear_out = torch.nn.Linear(hid_dim, num_classes)
        

    def forward(self, input: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # input: (N, D, T)
        # lengths: (N, ) Conformer가 패딩 이전 길이를 요구함

        # x: (N, D, T) --> (N, T, D)
        x = input.transpose(1, 2)

        # x: (N, T, D) --> (N, T, E)
        x = self.linear1(x)

        # x: (N, T, E) ++ (1, 1, E) --> (N, T+1, E)
        x = torch.cat([self.class_token.expand(x.size(0), -1, -1), x], dim=1)
        
        # x: (N, T+1, E) --> (N, T+1, E)
        # 클래스 토큰으로 인해 lengths + 1
        x, lengths = self.backbone(x, lengths + 1)

        # x: (N, T+1, E) --> (N, E)
        x =  x[:, 0]

        # x: (N, E) --> (N, C)
        x = self.linear_out(x)

        # output: (N, C) 
        return x