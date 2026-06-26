from __future__ import annotations

import pandas as pd

from latent_uq.data.ctpet3d_transforms import train_transforms, test_transforms


class CTPET3DDataset:
    def __init__(
        self,
        annotation_A: str,
        annotation_B: str | None = None,
        split: str = "train",
    ):
        self.ct_info = pd.read_csv(annotation_A)
        self.pet_info = pd.read_csv(annotation_B) if annotation_B else self.ct_info
        self.split = split

        if split == "train":
            self.transform = train_transforms
        else:
            self.transform = test_transforms

    def __len__(self):
        return len(self.ct_info)

    def __getitem__(self, idx):
        row_ct = self.ct_info.iloc[idx]
        row_pet = self.pet_info.iloc[idx]

        return {
            "A": row_ct["CT_Path"],
            "B": row_pet["PET_Path"],
            "case_id": str(row_ct["CT_Path"]),
        }
