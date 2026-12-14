import torch
from torch.utils.data import Dataset
from pathlib import Path
import os 
import numpy as np
import json


class BraTSSanityDataset(Dataset):
    def __init__(self, data_root: str, mode: str, input_modality, transforms=None):
        super(BraTSSanityDataset, self).__init__()

        assert mode in ['train', 'val','test'], 'Unknown mode'
        self.mode = mode
        self.data_root = data_root
        self.input_modality = input_modality

        self.transforms = transforms
        self.case_names_input = sorted(list(Path(os.path.join(self.data_root, input_modality)).iterdir()))
        self.case_names_brainmask = sorted(list(Path(os.path.join(self.data_root, 'brainmask')).iterdir()))
        self.case_names_seg = sorted(list(Path(os.path.join(self.data_root, 'seg')).iterdir()))

    def __getitem__(self, index: int) -> tuple:
        name_input = self.case_names_input[index].name
        name_brainmask = self.case_names_brainmask[index].name
        name_seg = self.case_names_seg[index].name
        base_dir_input = os.path.join(self.data_root, self.input_modality, name_input)
        base_dir_brainmask = os.path.join(self.data_root, 'brainmask', name_brainmask)
        base_dir_seg = os.path.join(self.data_root, 'seg', name_seg)

        input = torch.from_numpy(np.load(base_dir_input).astype(np.float32)).unsqueeze(0)
        brain_mask =  torch.from_numpy(np.load(base_dir_brainmask).astype(np.float32)).unsqueeze(0)
        seg =  torch.from_numpy(np.load(base_dir_seg).astype(np.float32)).unsqueeze(0)
        
        seg = self.transforms(seg)
        seg = (seg > seg.min())

        item = {'image': self.transforms(input), 'brainmask': self.transforms(brain_mask), 'seg': seg}

        return item

    def __len__(self):
        return len(self.case_names_input)


class PreExtractedSliceDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = Path(root_dir)
        self.files = sorted(self.root_dir.glob("*.pt"))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        sample = torch.load(self.files[idx], map_location="cpu")


        return {"image": sample.squeeze(-1)}



class MemmapSliceDataset(Dataset):
    """Lazy per-worker mapping; works with torch.utils.data.Subset."""
    def __init__(self, cache_dir):
        self.cache_dir = Path(cache_dir)
        self.info = json.loads((self.cache_dir / 'info.json').read_text())
        self.path = self.cache_dir / 'images.npy'
        self._array = None

    def __len__(self):
        return self.info['shape'][0]

    def __getitem__(self, index):
        if self._array is None:
            self._array = np.load(self.path, mmap_mode='r')
            if list(self._array.shape) != self.info['shape']:
                raise ValueError('Cached data shape differs from info.json')
        return {'image': torch.from_numpy(np.array(self._array[index], copy=True)),
                'index': int(index)}

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_array'] = None
        return state




class MemmapSliceDatasetSeg(
    torch.utils.data.Dataset
):
    """
    Lazy image + mask memmap dataset.

    Memmaps are opened independently inside each worker.

    This dataset can therefore safely be used with:

        torch.utils.data.DataLoader
        torch.utils.data.Subset
        DistributedSampler

    without loading the full cache into RAM.
    """

    def __init__(self, cache_dir):
        self.cache_dir = Path(cache_dir)

        info_path = (
            self.cache_dir
            / "info.json"
        )

        if not info_path.exists():
            raise FileNotFoundError(
                info_path
            )

        self.info = json.loads(
            info_path.read_text()
        )

        self.image_path = (
            self.cache_dir
            / "images.npy"
        )

        self.mask_path = (
            self.cache_dir
            / "masks.npy"
        )

        if not self.image_path.exists():
            raise FileNotFoundError(
                self.image_path
            )

        if not self.mask_path.exists():
            raise FileNotFoundError(
                self.mask_path
            )

        # Memmaps are deliberately not opened here.
        self._images = None
        self._masks = None

    def __len__(self):
        return self.info[
            "image_shape"
        ][0]

    def _open_memmaps(self):
        if self._images is not None:
            return

        self._images = np.load(
            self.image_path,
            mmap_mode="r",
        )

        self._masks = np.load(
            self.mask_path,
            mmap_mode="r",
        )

        # ---------------------------------------------------------
        # Validate image cache
        # ---------------------------------------------------------
        if (
            list(self._images.shape)
            != self.info["image_shape"]
        ):
            raise ValueError(
                "Cached image shape differs "
                "from info.json: "
                f"{self._images.shape} vs "
                f"{self.info['image_shape']}"
            )

        # ---------------------------------------------------------
        # Validate mask cache
        # ---------------------------------------------------------
        if (
            list(self._masks.shape)
            != self.info["mask_shape"]
        ):
            raise ValueError(
                "Cached mask shape differs "
                "from info.json: "
                f"{self._masks.shape} vs "
                f"{self.info['mask_shape']}"
            )

        # ---------------------------------------------------------
        # Synchronization invariant
        # ---------------------------------------------------------
        if (
            len(self._images)
            != len(self._masks)
        ):
            raise ValueError(
                "Number of cached images "
                "and masks differs: "
                f"{len(self._images)} vs "
                f"{len(self._masks)}"
            )

    def __getitem__(self, index):
        self._open_memmaps()

        # Explicit copy:
        #
        # - avoids PyTorch warnings for read-only mmap-backed arrays
        # - returned tensor is writable
        # - only one slice is copied, not the complete cache
        image = torch.from_numpy(
            np.array(
                self._images[index],
                copy=True,
            )
        )

        mask = torch.from_numpy(
            np.array(
                self._masks[index],
                copy=True,
            )
        )

        return {
            "image": image,
            "seg": mask,
            "index": int(index),
        }

    def __getstate__(self):
        state = self.__dict__.copy()

        # DataLoader workers reopen their own mmap handles.
        state["_images"] = None
        state["_masks"] = None

        return state

