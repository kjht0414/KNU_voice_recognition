# <audio/feat_file_id>  <path>

in_scp_path = "./scp/mfbank40_audiomnist.scp"
out_scp_path = "./scp/mfbank40_audiomnist_{}.scp"

# split_info = {
#     "train":{"spk":(1, 20), "sess":(0, 19)},
#     "dev":{"spk":(21, 30), "sess":(20, 29)},
#     "eval":{"spk":(31, 60), "sess":(30, 49)},
# }

def read_scp(path: str) -> dict:
    utt2path = {}
    with open(path, 'r') as f:
        for line in f.readlines():
            utt_id, utt_path = line.strip().split('\t')
            utt2path[utt_id] = utt_path

    return utt2path

# def write_scp(path: str, dict) -> None:
#     with open(path, 'w') as f:
#         for utt_id, utt_path in dict.items():
#             f.write(f"{utt_id}\t{utt_path}\n")

def main() -> None:
    utt2path = read_scp(in_scp_path)

    # f_map = {}
    # for name, config in split_info.items():

    with open(out_scp_path.format("train"), 'w') as f_train, \
        open(out_scp_path.format("dev"), 'w') as f_dev, \
        open(out_scp_path.format("eval"), 'w') as f_eval:
            for utt_id, utt_path in utt2path.items():
                txt, spk, sess = map(int, utt_id.split('_'))

                # Train
                if 1 <= spk <= 20 and 0 <= sess <= 19:
                    f_train.write(f"{utt_id}\t{utt_path}\n")

                # Dev
                elif 21 <= spk <= 30 and 20 <= sess <= 29:
                    f_dev.write(f"{utt_id}\t{utt_path}\n")

                # Eval
                elif 31 <= spk <= 60 and 30 <= sess <= 49:
                    f_eval.write(f"{utt_id}\t{utt_path}\n")

if __name__ == "__main__":
    main()