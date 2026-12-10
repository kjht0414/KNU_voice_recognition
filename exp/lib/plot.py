# train / eval 에서 얻은 기록을 plot으로 출력하는 모듈
import numpy as np
import matplotlib.pyplot as plt

from os import makedirs
from os.path import abspath, dirname

from typing import List, Literal

def plot_loss(
        loss_list: List[float],
        save_path: str,
        x_label: str,
        title: str,
        is_show: bool = False
    ) -> None:

    if not loss_list:
        return

    plt.figure(figsize=(10, 5))

    plt.plot(
        np.arange(1, len(loss_list) + 1),
        loss_list,
        label="Training Loss",
        alpha=0.7
    )

    plt.xlabel(x_label)
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)

    save_path = abspath(save_path)
    makedirs(dirname(save_path), exist_ok=True)

    plt.savefig(
        save_path,
        dpi=200,
        bbox_inches="tight"
    )

    if is_show:
        plt.show()

    plt.close()

def plot_acc(
        acc_list: List[float],
        save_path: str,
        x_label: str,
        title: str,
        is_show: bool = False,
        mark_max: bool = False,
        value_mode: Literal['percent', 'ratio'] = 'ratio'
    ) -> None:

    if not acc_list:
        return

    acc_array = np.asarray(acc_list, dtype=float)

    # 최대값 위치
    max_idx = np.argmax(acc_array)
    max_value = acc_array[max_idx]

    # 표시 단위 변환
    if value_mode == "percent":
        plot_data = acc_array * 100
        y_label = "Accuracy (%)"
        display_max = max_value * 100
    elif value_mode == "ratio":
        plot_data = acc_array
        y_label = "Accuracy"
        display_max = max_value
    else:
        raise ValueError(f"Invalid value_mode: {value_mode}")

    plt.figure(figsize=(10, 5))

    plt.plot(
        np.arange(1, len(plot_data) + 1),
        plot_data,
        label="Accuracy",
        alpha=0.7
    )

    # 최댓값 표시
    if mark_max:
        max_x = max_idx + 1
        plt.scatter(
            max_x,
            display_max,
            color="red",
            zorder=3,
            label="Maximum"
        )
        plt.annotate(
            f"{display_max:.4f}",
            xy=(max_x, display_max),
            xytext=(5, 10),
            textcoords="offset points",
            ha="left"
        )

    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)

    save_path = abspath(save_path)
    makedirs(dirname(save_path), exist_ok=True)

    plt.savefig(
        save_path,
        dpi=200,
        bbox_inches="tight"
    )

    if is_show:
        plt.show()

    plt.close()

def plot_batch_loss(
        loss_list:List[float], # train에서 batch 단위 loss 기록
        save_path:str,
        is_show:bool = False
    )->None:

    plot_loss(
        loss_list=loss_list,
        save_path=save_path,
        x_label="Batch",
        title="Training Batch Loss",
        is_show=is_show
    )

def plot_epoch_loss(
        loss_list: List[float], # eval에서 epoch 단위 loss 기록
        save_path: str,
        is_show: bool = False
    ) -> None:

    plot_loss(
        loss_list=loss_list,
        save_path=save_path,
        x_label="Epoch",
        title="Eval Epoch Avg Loss",
        is_show=is_show
    )

def plot_epoch_acc(
        acc_list: List[float], # eval에서 epoch 단위 acc 기록
        save_path: str,
        is_show: bool = False,
        value_mode:Literal['percent', 'ratio'] = 'ratio'
    )->None:

    plot_acc(
        acc_list=acc_list,
        save_path=save_path,
        x_label="Epoch",
        title="Eval Accuracy",
        is_show=is_show,
        mark_max=True,
        value_mode=value_mode,
    )
