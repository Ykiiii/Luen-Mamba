import torch
import torch.nn as nn
import torch.nn.functional as F
from .module_deltaLsize_1xn_in_x_proj import ModelArgs,MambaBlock,ResidualBlock # 原始mam


class CircularArray:
    def __init__(self, size):
        self.size = size
        self.array = [None] * size
        self.current_index = 0  # 当前写入位置
        self.fulled = False

    def append(self, value):
        self.array[self.current_index] = value
        self.current_index = (self.current_index + 1) % self.size
        if not self.fulled and self.current_index == 0:
            self.fulled = True

    def __getitem__(self, index):
        if isinstance(index, int):
            return self.array[index]
        else:
            raise TypeError("索引必须是整数")

class KamBlock(nn.Module):
    def __init__(self, model_dim, state_dim,
                batch_size, conv_width, expand_factor):
        super(KamBlock, self).__init__()
        global grad_cb
        grab_cb = None
        args = ModelArgs(d_model=model_dim,n_layer=state_dim,batch_size=batch_size,d_state=16,
                        d_conv=conv_width,vocab_size=16,expand=expand_factor,
                        #  d_state=64,
                        )
        # self.fc1 = nn.Linear(input_dim, model_dim)  # 输入层
        self.mamba = MambaBlock(args)
        self.relu0 = nn.ReLU()
        self.dropout = nn.Dropout(p=0.5)
        self.relu = nn.ReLU()
    def forward(self, x, loss_mem=None):
        x0 = x
        x = self.mamba(x, loss_mem)
        if torch.is_grad_enabled():
            self.mamba.intermediate_output.register_hook(lambda grad: grad_cb.append(grad.clone()))
            if grad_cb is None:
                print(f"grad_cb is None")
        x = self.relu0(x)
        x = self.dropout(x)
        x = self.relu(x+x0)
        return x