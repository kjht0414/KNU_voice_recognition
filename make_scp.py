# <audio_file_id>   <path>
import glob
from os import makedirs
from os.path import abspath, basename, splitext, exists

src_dir = "./data"
output_dir = "./scp"
output_path = f"{output_dir}/wav_audiomnist.scp"

def main() -> None:
    if not exists(output_dir):
        makedirs(output_dir)
        
    with open(output_path, "w") as f:
        for path in glob.glob(f"{src_dir}/*/*.wav"):
            audio_id = splitext(basename(path))[0]
            path = abspath(path)

            f.write(f"{audio_id}\t{path}\n")
            print(f"{audio_id}\t{path}")

if __name__ == "__main__":
    main()