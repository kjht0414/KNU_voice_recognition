import numpy as np
import torch

from lib.data import CustomDataset
from lib.model import CustomModel
from lib.iterfn import train_one_epoch, eval_fn
from lib.plot import plot_batch_loss, plot_epoch_loss, plot_epoch_acc

from tqdm import tqdm
from os import makedirs
from os.path import join, abspath, dirname

SEED = 0

# 학습 데이터 스크립트(.scp) 파일 패스
train_feat_scp_path = "./scp/mfbank40_audiomnist_train.scp"
dev_feat_scp_path = "./scp/mfbank40_audiomnist_dev.scp"

# best acc 모델 가중치 저장 패스
best_model_dir_path = "./models/"
best_model_file = "./best_model.pth"
best_model_path = abspath(join(best_model_dir_path, best_model_file))
makedirs(dirname(best_model_path), exist_ok=True)

# plot 저장 패스
plot_dir_path = "./plots/"
batch_loss_path = "./batch_loss_record.jpg"
epoch_loss_path = "./epoch_loss_record.jpg"
epoch_acc_path = "./epoch_acc_record.jpg"

# 학습 파라미터
batch_size = 32
num_mel_bins = 40
num_classes = 10
hid_dim = 128
num_layer = 3
lr = 1e-03
num_epochs = 30

collect_loss_batch = True # Train 과정에서 batch 마다 '평균' loss 기록
is_show = True

def preprocess_fn(x: np.ndarray) -> np.ndarray:
    # x: (D, T) -> (D, 1)
    x_mean = np.mean(x, axis=1, keepdims=True)
    x_std = np.std(x, axis=1, keepdims=True)

    return (x - x_mean) / (x_std + 1e-8)

def main() -> None:
    # device = torch.device("cuda:0")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # records
    batch_loss_list = [] # Train 과정에서 batch 마다 '평균' loss 기록
    dev_loss_list = [] # Dev 과정에서 epoch 마다 avg loss 기록
    dev_acc_list = [] # Dev 과정에서 epoch 마다 acc 기록

    best_acc = 0

    # Load data (& pre-process)
    dataset_train = CustomDataset(
        train_feat_scp_path, 
        preprocess_fn=preprocess_fn
    )

    dataset_dev = CustomDataset(
        dev_feat_scp_path,
        preprocess_fn=preprocess_fn
    )

    loader_train = torch.utils.data.DataLoader(
        dataset_train, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=1, 
        pin_memory=True, 
        drop_last=False, 
        collate_fn=CustomDataset.collate_fn, 
    )

    # Dev은 순서가 중요치 않을것 같아 shuffle = False
    loader_dev = torch.utils.data.DataLoader(
        dataset_dev, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=1, 
        pin_memory=True, 
        drop_last=False, 
        collate_fn=CustomDataset.collate_fn, 
    )

    # Define model (& optimizer ...)
    model = CustomModel(
        in_dim=num_mel_bins,
        num_classes=num_classes,
        hid_dim=hid_dim,
        num_layer=num_layer
    )

    optimizer = torch.optim.AdamW(
        params=model.parameters(),
        lr=lr,
    )

    # Train iteratively
    with tqdm(
        total=num_epochs,
        position=0,
        desc=f"[Epoch: 0/{num_epochs}]",
        postfix={
            'loss':'nan',
            'acc':'nan',
        }
        ) as q_bar:
        for epoch in range(num_epochs):
        
            record_loss = train_one_epoch(
                model, 
                loader_train, 
                optimizer, 
                device, 
                pos=1, 
                collect_loss=collect_loss_batch
                )

            # torch.save(model.state_dict(), "...")

            dev_res = eval_fn(model, loader_dev, device, pos=1, desc="[Dev]")
            total_loss, total_correct, total_samples = dev_res
            avg_loss = total_loss / total_samples
            acc = total_correct / total_samples

            # 기록
            if record_loss is not None:
                batch_loss_list.extend(record_loss)
            dev_loss_list.append(avg_loss)
            dev_acc_list.append(acc)

            # best 모델 저장
            if best_acc < acc:
                best_acc = acc
                torch.save(model.state_dict(), best_model_path)
                q_bar.write(f"Best Model saved! Epoch:{epoch+1}, Acc:{100. * acc:.2f}%")

            # tqdm update
            q_bar.set_postfix(
                {
                    'avg loss': f"{avg_loss:.3f}",
                    'acc':f"{100. * total_correct / total_samples:.2f}% ({total_correct}/{total_samples})"
                }
            )
            q_bar.set_description(f"[Epoch: {epoch + 1}/{num_epochs}]")
            q_bar.update()

    # 플롯 출력
    if collect_loss_batch:
        plot_batch_loss(
            batch_loss_list,
            join(plot_dir_path, batch_loss_path),
            is_show=is_show,
            )
    plot_epoch_loss(
        dev_loss_list,
        join(plot_dir_path, epoch_loss_path),
        is_show=is_show,
        )
    plot_epoch_acc(
        dev_acc_list,
        join(plot_dir_path, epoch_acc_path),
        is_show=is_show,
        )

    print("plot saved!")

    # for key, feat, label_txt, label_spk in loader_train:
    #     print(*map(lambda x:x.shape, (feat, label_txt, label_spk)))

    # 

if __name__ == "__main__":
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    main()