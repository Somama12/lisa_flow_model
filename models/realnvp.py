

import torch
import torch.nn as nn

class RealNVP(nn.Module):
    def __init__(self, dim=11, hidden_dim=256):
        super(RealNVP, self).__init__()
        self.dim_a = dim // 2
        self.dim_b = dim - self.dim_a

        self.net_s1 = self._build_net(self.dim_b, self.dim_a, hidden_dim)
        self.net_t1 = self._build_net(self.dim_b, self.dim_a, hidden_dim)
        self.net_s2 = self._build_net(self.dim_a, self.dim_b, hidden_dim)
        self.net_t2 = self._build_net(self.dim_a, self.dim_b, hidden_dim)
        self.net_s3 = self._build_net(self.dim_a, self.dim_b, hidden_dim)
        self.net_t3 = self._build_net(self.dim_a, self.dim_b, hidden_dim)
        self.net_s4 = self._build_net(self.dim_b, self.dim_a, hidden_dim)
        self.net_t4 = self._build_net(self.dim_b, self.dim_a, hidden_dim)

    def _build_net(self, input_dim, output_dim, hidden_dim):
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        if x.shape[1] != (self.dim_a + self.dim_b):
            raise ValueError(f"Expected input dimension {self.dim_a + self.dim_b}, got {x.shape[1]}")
        x_a, x_b = x[:, :self.dim_a], x[:, self.dim_a:]
        s1, t1 = self.net_s1(x_b), self.net_t1(x_b)
        y_a = x_a * torch.exp(s1) + t1
        s2, t2 = self.net_s2(y_a), self.net_t2(y_a)
        y_b = x_b * torch.exp(s2) + t2
        x_a, x_b = y_b, y_a
        s3, t3 = self.net_s3(x_b), self.net_t3(x_b)
        y_a = x_a * torch.exp(s3) + t3
        s4, t4 = self.net_s4(y_a), self.net_t4(y_a)
        y_b = x_b * torch.exp(s4) + t4
        return torch.cat([y_a, y_b], dim=1), s1.sum(dim=1) + s2.sum(dim=1) + s3.sum(dim=1) + s4.sum(dim=1)

    def inverse(self, y):
        if y.shape[1] != (self.dim_a + self.dim_b):
            raise ValueError(f"Expected input dimension {self.dim_a + self.dim_b}, got {y.shape[1]}")
        y_a, y_b = y[:, :self.dim_b], y[:, self.dim_b:]
        s4, t4 = self.net_s4(y_a), self.net_t4(y_a)
        x_b = (y_b - t4) * torch.exp(-s4)
        s3, t3 = self.net_s3(x_b), self.net_t3(x_b)
        x_a = (y_a - t3) * torch.exp(-s3)
        x_b, x_a = x_a, x_b
        s2, t2 = self.net_s2(x_a), self.net_t2(x_a)
        x_b_prev = (x_b - t2) * torch.exp(-s2)
        s1, t1 = self.net_s1(x_b_prev), self.net_t1(x_b_prev)
        x_a_prev = (x_a - t1) * torch.exp(-s1)
        return torch.cat([x_a_prev, x_b_prev], dim=1)
