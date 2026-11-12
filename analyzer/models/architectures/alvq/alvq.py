import numpy as np
import torch
import torch.nn as nn


class alvqnet(nn.Module):
    """ALVQ (adaptive learned vector quantization) prototype-classification model."""

    def __init__(self, **kwargs) -> None:
        super().__init__()

        self.n_feats = kwargs['n_feats']
        self.n_classes = kwargs['n_classes']

        self.row_count = kwargs.get('matrix_row_count')
        self.matrix_per_proto = kwargs.get('matrix_per_proto')
        self.learnable_prototypes = kwargs.get('learnable_prototypes')

        if self.row_count is None:
            self.row_count = self.n_feats

        if self.learnable_prototypes is None:
            self.learnable_prototypes = True

        if self.matrix_per_proto is None:
            self.matrix_per_proto = False

        if (kwargs.get('verbose') == True):
            print(f'Number of models: {self.n_combinations}')
            print(f'Matrix rank: {self.row_count}')
            print(f'Learnable prototypes: {self.learnable_prototypes}')
            print(f'Matrix per prototype: {self.matrix_per_proto}')

        initial_protos = torch.ones((self.n_classes, self.n_feats), dtype=torch.float32) * (1 / np.sqrt(self.n_feats))

        if self.learnable_prototypes:
            self.protos = nn.Parameter(initial_protos, requires_grad=True)
        else:
            self.protos = nn.Parameter(initial_protos, requires_grad=False)

        if self.matrix_per_proto:
            mat = 2 * torch.rand((self.n_classes, self.row_count, self.n_feats), dtype=torch.float32) - 1
        else:
            mat = 2 * torch.rand((1, self.row_count, self.n_feats), dtype=torch.float32) - 1

        self.mat = nn.Parameter(mat, requires_grad=True)

    def log_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        """Return log class probabilities for feature vectors `x`."""
        x = self.mapped_cosine_similarities(x)
        return torch.log_softmax(10.0 * x, dim=-1)

    def mapped_cosine_similarities(self, x: torch.Tensor) -> torch.Tensor:
        """Return cosine similarity of `x` to each prototype in the learned metric space."""
        mapped_protos = self.mat @ self.protos[..., None]
        mapped_protos = mapped_protos.squeeze(-1)

        x = x[..., None, :, None]
        mapped_x = self.mat @ x
        mapped_x = mapped_x.squeeze(-1)

        cos = torch.nn.CosineSimilarity(dim=-1)
        similarities = cos(mapped_x, mapped_protos)
        return similarities

    def inference(self, x: torch.Tensor) -> torch.Tensor:
        """Return the predicted class index for each feature vector in `x`."""
        with torch.no_grad():
            x = self.mapped_cosine_similarities(x)
            return x.argmax(-1)


def load_alvq(path: str) -> alvqnet:
    """
    Load an ALVQ model from a checkpoint holding its constructor `config` and `state_dict`.

    The checkpoint contains only plain data, so it loads with `weights_only=True` and does not
    depend on the module path the class had when it was trained.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    net = alvqnet(**checkpoint["config"])
    net.load_state_dict(checkpoint["state_dict"])
    return net
