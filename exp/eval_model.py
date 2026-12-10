import numpy as np
import torch

from lib.data import CustomDataset
from lib.model import CustomModel
from lib.iterfn import eval_fn

from tqdm import tqdm
from train_model import preprocess_fn
from os.path import join, abspath, exists

SEED = 0

# 평가 데이터 스크립트(.scp) 파일 패스
eval_feat_scp_path = "./scp/mfbank40_audiomnist_eval.scp"

# 모델 가중치 패스
model_dir_path = "./models/"
model_file = "./best_model.pth"
model_path = abspath(join(model_dir_path, model_file))

batch_size = 32
num_mel_bins = 40
num_classes = 10
hid_dim = 128
num_layer = 3

def main():
    if not exists(model_path):
        raise Exception()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Load data (& pre-process)
    dataset_eval = CustomDataset(
        eval_feat_scp_path, 
        preprocess_fn=preprocess_fn
    )

    loader_eval = torch.utils.data.DataLoader(
        dataset_eval, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=1, 
        pin_memory=True, 
        drop_last=False, 
        collate_fn=CustomDataset.collate_fn, 
    )

    # Define model
    model = CustomModel(
        in_dim=num_mel_bins,
        num_classes=num_classes,
        hid_dim=hid_dim,
        num_layer=num_layer
    )

    # Load Parameters
    model = model.to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))

    # Evaluate
    eval_res = eval_fn(model, loader_eval, device, pos=0, desc="[Eval]")
    total_loss, total_correct, total_samples = eval_res
    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples

    print(f"Evaluation Completed!")
    print(f"Avg Loss: {avg_loss:.3f}")
    print(f"Accuracy: {100. * avg_acc:.2f}% ({total_correct}/{total_samples})")


if __name__ == "__main__":
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    main()