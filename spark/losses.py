

import torch
from torch import nn
from torch.nn import functional as F


def ordinal_triplet_loss(projection, target, margin=0.05, minimum_label_gap=0.1):
    """Use triplets whose target-distance gap exceeds the threshold in standardized target units."""
    size = target.shape[0]
    if size < 3:
        return projection.sum() * 0.0, projection.new_zeros(())
    projection = F.normalize(projection, dim=-1)
    feature_distance = torch.cdist(projection, projection, p=2)
    label_distance = torch.cdist(target, target, p=1)
    valid = label_distance.unsqueeze(2) + minimum_label_gap < label_distance.unsqueeze(1)
    index = torch.arange(size, device=target.device)
    valid &= index.view(-1, 1, 1) != index.view(1, -1, 1)
    valid &= index.view(-1, 1, 1) != index.view(1, 1, -1)
    valid &= index.view(1, -1, 1) != index.view(1, 1, -1)
    if not torch.any(valid):
        return projection.sum() * 0.0, projection.new_zeros(())
    violations = F.softplus(feature_distance.unsqueeze(2) - feature_distance.unsqueeze(1) + margin)
    return violations[valid].mean(), valid.sum().to(projection.dtype)


class RegressionOrderingLoss(nn.Module):
    def __init__(self, huber_beta=1.0, rank_weight=0.005, rank_warmup_epochs=20,
                 rank_margin=0.05, rank_label_gap=0.1):
        super().__init__()
        if huber_beta <= 0 or min(rank_weight, rank_warmup_epochs, rank_margin, rank_label_gap) < 0:
            raise ValueError("Invalid loss settings.")
        self.huber_beta = huber_beta
        self.rank_weight = rank_weight
        self.rank_warmup_epochs = rank_warmup_epochs
        self.rank_margin = rank_margin
        self.rank_label_gap = rank_label_gap

    def forward(self, outputs, target, epoch=1, collect_gradients=False):
        regression = F.smooth_l1_loss(outputs["prediction"], target, beta=self.huber_beta)
        order, count = ordinal_triplet_loss(outputs["order_projection"], target,
                                          self.rank_margin, self.rank_label_gap)
        scale = min(1.0, epoch / self.rank_warmup_epochs) if self.rank_warmup_epochs else 1.0
        weight = self.rank_weight * scale
        regression_norm, ordering_norm = regression.new_zeros(()), regression.new_zeros(())
        if collect_gradients and torch.is_grad_enabled():
            descriptor = outputs["joint_descriptor"]
            regression_gradient = torch.autograd.grad(regression, descriptor, retain_graph=True)[0]
            ordering_gradient = torch.autograd.grad(weight * order, descriptor, retain_graph=True, allow_unused=True)[0]
            regression_norm = regression_gradient.norm(dim=-1).mean()
            if ordering_gradient is not None:
                ordering_norm = ordering_gradient.norm(dim=-1).mean()
        loss = regression + weight * order
        return loss, {"regression_loss": regression.detach(), "order_loss": order.detach(),
                      "order_relations": count.detach(), "rank_weight": regression.new_tensor(weight),
                      "regression_h_grad_norm": regression_norm.detach(),
                      "weighted_order_h_grad_norm": ordering_norm.detach()}
