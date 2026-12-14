import glob
import os
import random

import cv2
import numpy as np
import skimage.io
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset


class CVPPPDataset(Dataset):
    def __init__(self, root_dir="./", type_="train", size=None, stems=False, transform=None,
                 resize_size=(512, 512), name="cvppp"):
        # We keep the original CVPPP reading path, but stop constructing
        # synthetic global/object targets. The dataset now returns only:
        # image, parts_instances, parts_labels.
        #
        # 中文理解：
        # 原项目里会从 parts_instances 再派生出一份 global_instances，
        # 也就是“只要是叶片像素，就属于这株植物”。
        # 但在单株实验里，这一层监督没有额外信息量，所以这里直接不做。
        #
        # resize_size / name 是为了让 komatsuna、msu 等同样式数据集复用本类：
        #   - resize_size：输出图的 (宽, 高)，CVPPP 沿用 512x512，
        #     小图数据集（komatsuna / msu）建议 256x256。
        #   - name：仅用于日志打印，不影响数据读取逻辑。
        self.root_dir = root_dir
        self.type = type_
        self.name = name

        image_list = glob.glob(os.path.join(self.root_dir, f"images/{self.type}/", "*_rgb.png"))
        image_list.sort()

        fg_list = glob.glob(os.path.join(self.root_dir, f"images/{self.type}/", "*_fg.png"))
        fg_list.sort()

        label_list = []
        if self.type != "test":
            label_list = glob.glob(os.path.join(self.root_dir, f"annos/{self.type}/", "*_label.png"))
            label_list.sort()

        # 只保留 rgb / fg / label 三件套齐全的样本，避免个别缺失标注导致越界。
        self.image_list, self.fg_list, self.label_list = self._filter_complete(
            image_list, fg_list, label_list
        )
        print(f"# image files: {len(self.image_list)}")
        print(f"# fg files: {len(self.fg_list)}")
        print(f"# label files: {len(self.label_list)}")

        if isinstance(resize_size, int):
            resize_size = (resize_size, resize_size)
        self.resize_size = tuple(resize_size)

        self.size = size
        self.real_size = len(self.image_list)
        self.transform = transform
        self.jitter = transforms.ColorJitter(
            brightness=0.03,
            contrast=0.03,
            saturation=0.03,
            hue=0.03,
        )

        print(f"Single-plant {self.name} Dataset created [{self.type}]")

    @staticmethod
    def _filter_complete(image_list, fg_list, label_list):
        """把 rgb / fg / label 按文件名主干对齐，只保留三件套都存在的样本。

        - 非 test 分割要求 label 也必须存在；
        - 缺失 fg 或 label 的 rgb 图会被直接跳过。
        """

        def stem_map(paths, suffix):
            return {os.path.basename(p)[: -len(suffix)]: p for p in paths}

        images = stem_map(image_list, "_rgb.png")
        fgs = stem_map(fg_list, "_fg.png")
        labels = stem_map(label_list, "_label.png")

        out_images, out_fgs, out_labels = [], [], []
        for stem in sorted(images):
            if stem not in fgs:
                continue
            if label_list and stem not in labels:
                continue
            out_images.append(images[stem])
            out_fgs.append(fgs[stem])
            out_labels.append(labels.get(stem))

        return out_images, out_fgs, out_labels

    def __len__(self):
        return self.real_size if self.size is None else self.size

    def __getitem__(self, index):
        index = index if self.size is None else random.randint(0, self.real_size - 1)
        sample = {}

        image = Image.open(self.image_list[index]).convert("RGB")
        fg = None
        if self.fg_list is not None and index < len(self.fg_list):
            try:
                fg = Image.open(self.fg_list[index])
            except (FileNotFoundError, OSError):
                fg = None

        image = image.resize(self.resize_size, resample=Image.BILINEAR)
        black_canvas = Image.new("RGB", image.size, 0)
        if fg is None:
            fg = Image.new("L", image.size, 255)
        else:
            fg = fg.convert("L")
            if fg.size != self.resize_size:
                fg = Image.fromarray(cv2.resize(np.asarray(fg), self.resize_size, interpolation=cv2.INTER_NEAREST))
        image = Image.composite(image, black_canvas, fg)
        fg_mask = fg.point(lambda p: 255 if p > 0 else 0).convert("L")

        width, height = image.size
        sample["image"] = image
        sample["im_name"] = self.image_list[index]

        if self.type != "test":
            # In this single-plant setup every non-zero instance id in the
            # label map corresponds to a leaf instance directly.
            #
            # labels 读进来后，本质上就是一张实例图：
            # - 0：背景
            # - 其他值：不同叶片
            labels = skimage.io.imread(self.label_list[index])
            if labels.ndim == 3:
                # 彩色标注（如 MSU val：每个叶片一种 RGB 颜色）：
                # 把每个唯一 RGB 颜色重编码成连续实例 id，而不是只取第一个通道。
                # 只取 R 通道会把共享同一 R 值的不同叶片合并，且 R=0 的叶片会被当成背景。
                h, w = labels.shape[:2]
                flat = labels.reshape(-1, 3)
                colors, inverse = np.unique(flat, axis=0, return_inverse=True)
                is_black = np.all(colors == 0, axis=1)
                new_ids = np.zeros(len(colors), dtype=np.uint8)
                new_ids[~is_black] = np.arange(1, int((~is_black).sum()) + 1, dtype=np.uint8)
                labels = new_ids[inverse].reshape(h, w)
            labels = cv2.resize(labels, self.resize_size, interpolation=cv2.INTER_NEAREST)

            label_ids = np.unique(labels)
            label_ids = label_ids[label_ids != 0]

            parts_instances = np.zeros((height, width), dtype=np.uint8)
            parts_labels = np.zeros((height, width), dtype=np.uint8)

            instance_counter = 0
            for label_id in label_ids:
                # 这里重新把实例 id 编成 1,2,3,...,K 连续编号，
                # 这样后面训练和评估都更稳定，也更容易读。
                instance_counter += 1
                mask = labels == label_id
                parts_instances[mask] = instance_counter
                parts_labels[mask] = 1

            sample["fg_mask"] = fg_mask

        if self.type == "train":
            # Augmentations must transform image and instance maps together.
            # 不然图像和标注会错位。
            if random.random() > 0.5:
                sample["image"] = sample["image"].transpose(Image.FLIP_TOP_BOTTOM)
                if self.type != "test":
                    parts_instances = np.flip(parts_instances, axis=0)
                    parts_labels = np.flip(parts_labels, axis=0)
                    sample["fg_mask"] = Image.fromarray(np.flip(np.array(sample["fg_mask"]), axis=0))

            if random.random() > 0.5:
                sample["image"] = self.jitter(sample["image"])

            if random.random() < 0.25:
                angle = random.uniform(-5.0, 5.0)

                img_np = np.array(sample["image"])
                h, w = img_np.shape[:2]
                transform = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)

                img_rot = cv2.warpAffine(
                    img_np,
                    transform,
                    (w, h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0),
                )
                sample["image"] = Image.fromarray(img_rot)

                if self.type != "test":
                    parts_instances = cv2.warpAffine(
                        parts_instances,
                        transform,
                        (w, h),
                        flags=cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0,
                    ).astype(np.uint8)

                    parts_labels = cv2.warpAffine(
                        parts_labels,
                        transform,
                        (w, h),
                        flags=cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0,
                    ).astype(np.uint8)
                    fg_mask_np = cv2.warpAffine(
                        np.array(sample["fg_mask"]),
                        transform,
                        (w, h),
                        flags=cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0,
                    ).astype(np.uint8)
                    sample["fg_mask"] = Image.fromarray(fg_mask_np)

        if self.type != "test":
            # Only parts targets are exported to the transform pipeline.
            # 注意：
            # - parts_instances 是实例 id 图
            # - parts_labels 是语义标签图，这里叶片前景统一记为 1
            sample["parts_instances"] = Image.fromarray(parts_instances)
            sample["parts_labels"] = Image.fromarray(parts_labels)
            if "fg_mask" not in sample:
                sample["fg_mask"] = fg_mask

        if self.transform is not None:
            sample = self.transform(sample)

        return sample
