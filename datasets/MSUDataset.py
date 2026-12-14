"""MSU dataset — 与 CVPPP 完全相同的目录/命名约定，仅尺寸不同。

- 目录结构：
    {root_dir}/images/{train|val}/*_rgb.png  原图
    {root_dir}/images/{train|val}/*_fg.png   前景 mask
    {root_dir}/annos/{train|val}/*_label.png 叶片实例标签（背景 0，实例 1..K）
- 原图尺寸：约 116 x 119（实际个别图有 1~3 像素的差异，统一 resize 即可）
- 推荐 resize：256 x 256（ERFNet encoder 下采样 8 倍后仍有 32x32，
  同时避免把约 118x118 拉到 512 时产生的过大插值模糊）
"""
from datasets.CVPPPDataset import CVPPPDataset


class MSUDataset(CVPPPDataset):
    def __init__(self, root_dir="./", type_="train", size=None, stems=False, transform=None,
                 resize_size=(256, 256)):
        super().__init__(
            root_dir=root_dir,
            type_=type_,
            size=size,
            stems=stems,
            transform=transform,
            resize_size=resize_size,
            name="msu",
        )
