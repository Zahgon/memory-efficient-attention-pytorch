import torch
from torch import nn
import torch.nn.functional as F

# helper function

def exists(val):
    pass

def eval_decorator(fn):
    pass

# top k filtering

def top_k(logits, thres = 0.9):
    pass

class AutoregressiveWrapper(nn.Module):
    def __init__(self, net, pad_value = 0):
        super().__init__()
        self.pad_value = pad_value
        self.net = net
        self.max_seq_len = net.max_seq_len

    @torch.no_grad()
    @eval_decorator
    def generate(self, start_tokens, seq_len, eos_token = None, temperature = 1., filter_thres = 0.9, **kwargs):
        pass

    def forward(self, x, **kwargs):
        pass
