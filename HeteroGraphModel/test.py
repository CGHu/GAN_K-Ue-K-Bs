import torch


@torch.no_grad()
def test_model(model, loss_module, loader, device):
    model.eval()
    total_loss = 0.0

    for data in loader:
        data = data.to(device)
        fi, w = model(data)
        loss = loss_module(data.H, data.h_trans, data.g_trans, w, fi)
        total_loss += float(loss.item())

    if len(loader) == 0:
        return 0.0
    return total_loss / len(loader)
