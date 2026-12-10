import torch

from typing import Tuple, List
from tqdm import tqdm


def train_one_epoch(
        model: torch.nn.Module, 
        loader: torch.utils.data.DataLoader, 
        optimizer: torch.optim.Optimizer, 
        device: str | torch.device | int,
        pos:int = 0,
        collect_loss:bool=True, # 학습 과정의 loss 를 기록함
        )->None|List[float]:
    model.to(device)
    model.train()

    loss_list = []

    loss_fn = torch.nn.CrossEntropyLoss(reduction="mean")
    with tqdm(
        total=len(loader),
        position=pos,
        leave=False,
        desc=f"[Train]",
        postfix={'loss':'nan'},
        ) as q_bar:
        for vars in loader:
            key, feat, label_txt, label_spk, feat_len = vars

            # (N, D, T)
            feat = feat.to(device)
            # (N, )
            label_txt = label_txt.to(device)
            # label_spk = label_spk.to(device)

            # (N, )
            feat_len = feat_len.to(device)

            # (N, C) == logits
            out = model(feat, feat_len)
            optimizer.zero_grad()

            loss = loss_fn(out, label_txt)
            loss.backward()

            optimizer.step()

            # '평균' loss 기록
            if collect_loss:
                loss_list.append(loss.item())

            q_bar.set_postfix(
                {
                    "loss": loss.item(),
                }
            )
            q_bar.update()

    if collect_loss:
        return loss_list
    else:
        return None

@torch.no_grad()
def eval_fn(
        model: torch.nn.Module, 
        loader: torch.utils.data.DataLoader,
        device: str | torch.device | int,
        pos:int = 0,
        desc:str="[Eval]",
        )->Tuple[float, int, int]:
    model.eval()

    total_correct = 0
    total_loss = 0
    total_samples = 0

    loss_fn = torch.nn.CrossEntropyLoss(reduction="mean")

    with tqdm(
        total=len(loader),
        position=pos,
        leave=False,
        desc=desc,
        postfix={
            'loss':'nan',
            'acc':'nan'
            },
        ) as q_bar:
        for vars in loader:
            key, feat, label_txt, label_spk, feat_len = vars
            
            # (N, D, T)
            feat = feat.to(device)
            # (N, )
            label_txt = label_txt.to(device)
            # label_spk = label_spk.to(device)

            # (N, )
            feat_len = feat_len.to(device)
            
            # (N, C) == logits
            out = model(feat, feat_len)

            # (N, C) -> (N, )
            pred = out.argmax(dim=1)

            loss = loss_fn(out, label_txt)
            
            batch_len = label_txt.size(0)
            # total 이기 때문에 reduction = 'mean' 이기 때문에 batch 길이로 복원
            total_loss += loss.item() * batch_len
            total_correct += (pred == label_txt).sum().item()
            total_samples += batch_len

            q_bar.set_postfix(
                {
                    'loss': f"{loss:.3f}",
                    'acc':f"{100. * total_correct / total_samples:.2f}% ({total_correct}/{total_samples})"
                }
            )
            q_bar.update()

    return total_loss, total_correct, total_samples