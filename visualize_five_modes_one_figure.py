from pathlib import Path
import argparse
from typing import List, Tuple, Optional

from PIL import Image
import matplotlib.pyplot as plt
from matplotlib import font_manager


# 每一项: (显示标签, 文件夹模板, 当前方法使用的 SNR)
ModeSpec = Tuple[str, str, Optional[str]]


CHINESE_FONT_CANDIDATES = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Micro Hei",
    "PingFang SC",
    "Heiti SC",
    "Arial Unicode MS",
]


def setup_chinese_font(font: Optional[str] = None):
    """设置 Matplotlib 中文字体，避免标题和坐标标签显示为方框。"""
    available_fonts = {f.name for f in font_manager.fontManager.ttflist}

    if font:
        # font 可以是字体名称，也可以是本地字体文件路径。
        font_path = Path(font)
        if font_path.exists():
            font_manager.fontManager.addfont(str(font_path))
            plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=str(font_path)).get_name()]
        else:
            plt.rcParams["font.sans-serif"] = [font]
    else:
        for candidate in CHINESE_FONT_CANDIDATES:
            if candidate in available_fonts:
                plt.rcParams["font.sans-serif"] = [candidate]
                break

    plt.rcParams["axes.unicode_minus"] = False


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "生成一张包含4个用户、5种资源分配方法的图像重建可视化对比图；"
            "支持为不同方法单独指定 SNR。"
        )
    )
    parser.add_argument(
        "--root",
        type=str,
        default="./final_test_result",
        help="保存各实验结果文件夹的根目录",
    )
    parser.add_argument(
        "--snr",
        type=str,
        default="10",
        help=(
            "默认 SNR 标签；当某个方法未单独指定 SNR 时使用该值，"
            "例如 0 / 5 / 10 / 15 / 20"
        ),
    )

    # 各资源分配方法的 SNR 覆盖设置。
    parser.add_argument("--balance_snr", type=str, default=None,
                        help="学习式均衡分配结果行使用的 SNR")
    parser.add_argument("--fixed_snr", type=str, default=None,
                        help="固定分配结果行使用的 SNR")
    parser.add_argument("--random_snr", type=str, default=None,
                        help="随机分配结果行使用的 SNR")
    parser.add_argument("--channel_greedy_snr", type=str, default=None,
                        help="信道贪心分配结果行使用的 SNR")
    parser.add_argument("--greedy_balanced_snr", type=str, default=None,
                        help="均衡信道贪心分配结果行使用的 SNR")

    parser.add_argument(
        "--num_users",
        type=int,
        default=4,
        help="每种方法保留的用户/图像数量",
    )
    parser.add_argument(
        "--compare_name",
        type=str,
        default="compare_batch_001.png",
        help="每个结果文件夹中的原图-重建图对比文件名",
    )
    parser.add_argument(
        "--padding",
        type=int,
        default=2,
        help="保存对比图时 torchvision make_grid 使用的 padding",
    )
    parser.add_argument(
        "--include_gt",
        action="store_true",
        default=True,
        help="在最上方加入原始图像行",
    )
    parser.add_argument(
        "--no_gt",
        dest="include_gt",
        action="store_false",
        help="不加入原始图像行",
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出图像路径；若不指定，则保存到 root 目录下",
    )
    parser.add_argument(
        "--font",
        type=str,
        default=None,
        help=(
            "可选：指定中文字体名称或字体文件路径，例如 SimHei、Microsoft YaHei，"
            "用于避免中文显示为方框"
        ),
    )
    parser.add_argument(
        "--mode",
        action="append",
        default=None,
        help=(
            "自定义方法定义。支持格式：\n"
            "  1) 标签=文件夹名\n"
            "  2) 标签=文件夹名@指定SNR\n"
            "文件夹名中可以包含 {snr}，程序会将其替换为对应 SNR。\n"
            "示例：--mode \"学习式均衡分配=new_channel_gain_balanced_snr{snr}@15\"\n"
            "可以多次使用。若不指定，则使用论文中的5种默认对比方法。"
        ),
    )
    return parser.parse_args()


def default_modes(args) -> List[ModeSpec]:
    # 按论文中的对比方法命名：学习式均衡分配、固定分配、随机分配、信道贪心分配、均衡信道贪心分配。
    return [
        ("学习式均衡分配", "new_channel_gain_balanced_snr{snr}", args.balance_snr or args.snr),
        ("固定分配", "new_channel_gain_balanced_snr{snr}_fixed", args.fixed_snr or args.snr),
        ("随机分配", "baseline_random_snr{snr}", args.random_snr or args.snr),
        (
            "信道贪心分配",
            "baseline_channel_greedy_snr{snr}",
            args.channel_greedy_snr or args.snr,
        ),
        (
            "均衡信道贪心分配",
            "baseline_channel_greedy_balanced_snr{snr}",
            args.greedy_balanced_snr or args.snr,
        ),
    ]


def parse_modes(mode_args: List[str], args) -> List[ModeSpec]:
    if not mode_args:
        return default_modes(args)

    modes: List[ModeSpec] = []
    for item in mode_args:
        if "=" not in item:
            raise ValueError(
                f"无效的 --mode 格式：{item}。应为 标签=文件夹名 或 标签=文件夹名@指定SNR"
            )
        label, folder_part = item.split("=", 1)
        label = label.strip()
        folder_part = folder_part.strip()

        if "@" in folder_part:
            folder_template, snr = folder_part.rsplit("@", 1)
            folder_template = folder_template.strip()
            snr = snr.strip()
        else:
            folder_template = folder_part
            snr = args.snr

        modes.append((label, folder_template, snr))
    return modes


def resolve_folder_name(folder_template: str, snr: Optional[str]) -> str:
    if snr is None:
        return folder_template
    if "{snr}" in folder_template:
        return folder_template.format(snr=snr)
    return folder_template


def split_compare_image(img_path: Path, num_users: int = 4, padding: int = 2):
    """
    假设保存的 compare 图是单行网格：
    [原图1, 重建1, 原图2, 重建2, 原图3, 重建3, 原图4, 重建4]
    一般由 torchvision.make_grid(..., nrow=8, padding=2) 生成。
    """
    img = Image.open(img_path).convert("RGB")
    W, H = img.size

    # 单行 torchvision 网格的高度为：H = single_h + 2 * padding
    single_h = H - 2 * padding
    single_w = single_h  # 实验保存结果通常是正方形图像

    total_slots = num_users * 2
    expected_w = total_slots * single_w + (total_slots + 1) * padding
    if abs(expected_w - W) > max(8, padding * 4):
        print(f"[警告] 图像宽度与预期不一致：{img_path}")
        print(f"       预期约为 {expected_w}，实际为 {W}")
        print("       程序将继续按照推断出的正方形尺寸进行裁剪。")

    gt_list = []
    rec_list = []

    y0 = padding
    y1 = y0 + single_h

    for idx in range(num_users):
        gt_col = 2 * idx
        rec_col = 2 * idx + 1

        x0_gt = padding + gt_col * (single_w + padding)
        x1_gt = x0_gt + single_w
        x0_rec = padding + rec_col * (single_w + padding)
        x1_rec = x0_rec + single_w

        gt = img.crop((x0_gt, y0, x1_gt, y1))
        rec = img.crop((x0_rec, y0, x1_rec, y1))
        gt_list.append(gt)
        rec_list.append(rec)

    return gt_list, rec_list


def main():
    args = parse_args()
    setup_chinese_font(args.font)
    modes = parse_modes(args.mode, args)
    root = Path(args.root)

    if args.output is None:
        output_path = root / "multi_user_reconstruction_visual_chinese.png"
    else:
        output_path = Path(args.output)

    loaded = []
    reference_gt = None

    for label, folder_template, snr in modes:
        folder_name = resolve_folder_name(folder_template, snr)
        img_path = root / folder_name / args.compare_name
        if not img_path.exists():
            raise FileNotFoundError(
                f"找不到对比图：{img_path}\n"
                f"请检查结果文件夹名称，或使用 --mode 自定义方法与文件夹对应关系。"
            )

        gt_list, rec_list = split_compare_image(
            img_path=img_path,
            num_users=args.num_users,
            padding=args.padding,
        )

        if reference_gt is None:
            reference_gt = gt_list

        loaded.append({
            "label": label,
            "snr": snr,
            "folder_name": folder_name,
            "img_path": img_path,
            "rec_list": rec_list,
        })

    nrows = len(loaded) + (1 if args.include_gt else 0)
    ncols = args.num_users

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(3.0 * ncols, 2.8 * nrows),
    )

    if nrows == 1 and ncols == 1:
        axes = [[axes]]
    elif nrows == 1:
        axes = [axes]
    elif ncols == 1:
        axes = [[ax] for ax in axes]

    row_offset = 0
    if args.include_gt:
        for c in range(ncols):
            ax = axes[0][c]
            ax.imshow(reference_gt[c])
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel("原始图像", fontsize=12, rotation=90, labelpad=16)
        row_offset = 1

    for r, item in enumerate(loaded, start=row_offset):
        for c in range(ncols):
            ax = axes[r][c]
            ax.imshow(item["rec_list"][c])
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(item["label"], fontsize=11, rotation=90, labelpad=16)

    title_row_idx = 0
    for c in range(ncols):
        axes[title_row_idx][c].set_title(f"用户{c + 1}", fontsize=12)

    unique_snrs = []
    for item in loaded:
        snr = item["snr"]
        if snr not in unique_snrs:
            unique_snrs.append(snr)

    if len(unique_snrs) == 1:
        fig_title = f"多用户图像重建可视化结果（SNR = {unique_snrs[0]} dB）"
    else:
        fig_title = "多用户图像重建可视化结果（各方法使用指定 SNR）"

    fig.suptitle(fig_title, fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    print(f"[已保存] {output_path}")
    print("\n[使用的方法]")
    for item in loaded:
        print(
            f"- {item['label']} | SNR={item['snr']} | 文件夹={item['folder_name']} | {item['img_path']}"
        )


if __name__ == "__main__":
    main()
