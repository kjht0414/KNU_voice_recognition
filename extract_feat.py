import librosa
import numpy as np
from os import makedirs
from os.path import exists, abspath

from multiprocessing import Pool
from tqdm import tqdm

sample_rate = 16000
n_mels = 40 # 80
eps = np.finfo(np.float32).eps

in_wav_scp_path = "./scp/wav_audiomnist.scp"
out_dir = "./feat/mfbank"
out_feat_scp_path = f"./scp/mfbank{n_mels}_audiomnist.scp"

def read_wav_scp(path: str) -> dict:
    wav2path = {}
    with open(path, 'r') as f:
        for line in f.readlines():
            wav_id, wav_path = line.strip().split('\t')
            wav2path[wav_id] = wav_path
            # print(wav_id, wav_path)

    return wav2path

def process(item):
    key, value = item
    sig, rate = librosa.load(value, sr=sample_rate)
    feat = librosa.feature.melspectrogram(
        y=sig,
        sr=rate,
        n_fft=512,
        hop_length=160,
        win_length=400,
        n_mels=n_mels,
    )
    feat = np.log(feat + eps)

    output_npy_path = f"{out_dir}/mfbank{n_mels}_{key}"
    output_npy_path = abspath(output_npy_path)

    np.save(output_npy_path, feat)
    # tqdm.write(f"{key}\t{output_npy_path}\t{feat.shape}")

    return key, output_npy_path

def main() -> None:
    if not exists(out_dir):
        makedirs(out_dir)

    wav2path = read_wav_scp(in_wav_scp_path)

    with open(out_feat_scp_path, 'w') as f_scp:
        with Pool(processes=4) as pool:
            results = pool.imap(process, wav2path.items(), chunksize=8)

            for key, output_npy_path in tqdm(results, total=len(wav2path), desc="Extracting", mininterval=0.5, smoothing=0.1):
                f_scp.write(f"{key}\t{output_npy_path}.npy\n")
        
        # for key, value in wav2path.items():
        #     sig, rate = librosa.load(value, sr=sample_rate)
        #     feat = librosa.feature.melspectrogram(
        #         y=sig,
        #         sr=rate,
        #         n_fft=512,
        #         hop_length=160,
        #         win_length=400,
        #         n_mels=n_mels,
        #     )
        #     feat = np.log(feat + eps)

        #     output_npy_path = f"{out_dir}/mfbank{n_mels}_{key}"
        #     output_npy_path = abspath(output_npy_path)

        #     f_scp.write(f"{key}\t{output_npy_path}.npy\n")

        #     np.save(output_npy_path, feat)

        #     print(f"{key}\t{output_npy_path}\t{feat.shape}")





    




if __name__ == "__main__":
    main()