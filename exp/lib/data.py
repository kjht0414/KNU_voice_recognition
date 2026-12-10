import numpy as np
import torch
from typing import Callable, Tuple, List

def read_scp(path: str) -> dict:
    utt2path = {}
    with open(path, 'r') as f:
        for line in f.readlines():
            utt_id, utt_path = line.strip().split('\t')
            utt2path[utt_id] = utt_path

    return utt2path

class CustomDataset(torch.utils.data.Dataset):
    def __init__(
            self, 
            utt2path_scp: str, 
            preprocess_fn: Callable | None = None
            ) -> None:
        utt2path = read_scp(utt2path_scp)

        self.key2feat = {}
        for utt, path in utt2path.items():
            feat = np.load(path)

            if not preprocess_fn is None:
                feat = preprocess_fn(feat)

            # # (D, T)
            # D, T = feat.shape
            # if T < seqlen:
            #     pad_width = [[0, 0], [0, seqlen - T]]
            #     feat = np.pad(feat, pad_width)
            # elif T > seqlen:
            #     feat = feat[:seqlen] # 뒤 부터 자르기
            #     # feat = feat[-seqlen:] 앞 부터 자르기
            # else:
            #     pass
            
            self.key2feat[utt] = feat

        self.keys = list(self.key2feat.keys())

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, index: int) -> Tuple[str, np.ndarray, int, int]:
        key = self.keys[index]
        feat = self.key2feat[key] # (D, T)
        label_txt, label_spk, _ = map(int, key.split('_'))
        return key, feat, label_txt, label_spk

    @staticmethod
    def collate_fn(
        batch: List[Tuple[str, np.ndarray, int, int]]
        ):
        feat_len_list = []

        key_list = []
        feat_list = []
        label_txt_list = []
        label_spk_list = []

        for key, feat, label_txt, label_spk in batch:
            key_list.append(key)
            label_txt_list.append(label_txt)
            label_spk_list.append(label_spk)

            D, T = feat.shape
            feat_len_list.append(T)

        seq_len_ref = max(feat_len_list)
        for _, feat, _, _ in batch:
            D, T = feat.shape
            if T < seq_len_ref:
                # pad
                feat_new = np.pad(feat, [[0, 0], [0, seq_len_ref-T]])
            else:
                feat_new = feat[..., :seq_len_ref]
            feat_list.append(feat_new)

        # feat_list = torch.from_numpy(np.asarray(feat_list, dtype=np.float32))
        # label_txt_list = torch.from_numpy(np.asarray(label_txt_list, dtype=np.int64))
        # label_spk_list = torch.from_numpy(np.asarray(label_spk_list, dtype=np.int64))
        
        feat_list = torch.tensor(np.array(feat_list), dtype=torch.float)
        label_txt_list = torch.tensor(np.array(label_txt_list), dtype=torch.long)
        label_spk_list = torch.tensor(np.array(label_spk_list), dtype=torch.long)
        # Conformer가 패딩 이전 길이를 요구함 (왜?)
        feat_len_list = torch.tensor(feat_len_list, dtype=torch.long)

        return key_list, feat_list, label_txt_list, label_spk_list, feat_len_list
        

