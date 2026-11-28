import torch
from einops import einsum
from statistics import variance
from einops import einsum
from torch.nn.init import trunc_normal_
import torch.nn as nn

#   in_dim (int): The size of the input dimension
#         out_dim (int): The size of the output dimension
#         weights (Float[Tensor, "d_out d_in"]): The linear weights to use
#         in_features (Float[Tensor, "... d_in"]): The output tensor to apply the function to

class Transgender:
    pass

def variance_and_std(in_features, out_features):
    var = 2/(in_features+out_features)
    std = (var)**(1/2)
    return std

class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):

        super().__init__()
        self.infeatures = in_features
        self.out_features = out_features
        self.device = device
        self.dtype = dtype
        std = variance_and_std(self.infeatures, self.out_features)
        self.weights = nn.Parameter(torch.empty((self.infeatures, self.out_features)))
        self.weights = trunc_normal_(self.weights, mean=0, std = std, a = -3*std, b=3*std)


    def forward(self, x : torch.Tensor):
        # x is (4,12,64)
        # w is (128,64)
        output = einsum(x, self.weights, "... d_in, d_out d_in -> ... d_out")
        # the output is B,T,128

        return output

class Embedding(nn.Module):
    def __init__(self, vocab_size, d_model, weights, token_ids = 0) -> None:
        std = variance_and_std(vocab_size, d_model)
        self.weights = nn.Parameter(torch.empty(token_ids,vocab_size, d_model))
        self.weights = trunc_normal_(self.weights, mean=0, std = std, a = -3*std, b=3*std)
        self.token_ids = token_ids

    def forward(self, token_ids):

        output = einsum(token_ids, self.weights, "Tensor ..., Tensor vocab_size d_model -> ... d_model")

        return output





#     Args:
#         vocab_size (int): The number of embeddings in the vocabulary
#         d_model (int): The size of the embedding dimension
#         weights (Float[Tensor, "vocab_size d_model"]): The embedding vectors to fetch from
#         token_ids (Int[Tensor, "..."]): The set of token ids to fetch from the Embedding layer
#   de
#     Returns:
#         Float[Tensor, "... d_model"]: Batch of embeddings returned by your Embedding layer.
#     """
#
