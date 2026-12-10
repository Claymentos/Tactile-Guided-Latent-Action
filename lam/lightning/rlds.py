import torch
import lightning as L

from lam.datasets.rlds_datasets import RLDSBatchTransform, RLDSDataset, EpisodicRLDSDataset


class RLDSModule(L.LightningDataModule):
    def __init__(
            self,
            data_dir,
            batch_size: int = 32,
            validation: bool = False,
            image_size: int = 224,
            shuffle_buffer_size: int = 100_000,
            episodic: bool = False,
            image_aug: bool = False,
            window_size: int = 1,
            data_mix: str = "droid",
            multiview: bool = False,
            randomize_view_order: bool = False,
            add_actions: bool = False,
            load_proprioception: bool = True,
            skip_based_on_frequency: bool = False,
            val_shuffle_buffer_size: int = None,
    ):
        super().__init__()
        self.data_dir = data_dir
        # image_size : un entier (image carrée) ou un couple (hauteur, largeur)
        height, width = (image_size, image_size) if isinstance(image_size, int) else (int(s) for s in image_size)
        self.default_image_resolution = (3, height, width)
        self.shuffle_buffer_size = shuffle_buffer_size
        # Validation : nombre de clips mis en cache en RAM (puis mélangés dans un buffer de même taille). None : comme
        # shuffle_buffer_size. Plus petit = moins de mémoire ; il suffit qu'il couvre les clips lus (limit_val_batches).
        self.val_shuffle_buffer_size = val_shuffle_buffer_size or shuffle_buffer_size
        self.episodic = episodic
        self.image_aug = image_aug
        self.data_mix = data_mix
        self.batch_size = batch_size
        self.validation = validation
        self.window_size = window_size
        self.load_camera_views = ("primary",) if not multiview else ("primary", "secondary")
        self.randomize_view_order = randomize_view_order
        self.add_actions = add_actions
        self.load_proprioception = load_proprioception
        self.skip_based_on_frequency = skip_based_on_frequency

    def build_dataset(self, train=True):
        batch_transform = RLDSBatchTransform(self.load_camera_views, self.randomize_view_order, self.add_actions, self.load_proprioception)

        cls = RLDSDataset if not self.episodic else EpisodicRLDSDataset

        dataset = cls(
            self.data_dir,
            self.data_mix,
            batch_transform,
            resize_resolution=self.default_image_resolution[1:],
            shuffle_buffer_size=self.shuffle_buffer_size if train else self.val_shuffle_buffer_size,
            train=train,
            image_aug=self.image_aug,
            window_size=self.window_size,
            load_camera_views=self.load_camera_views,
            load_proprioception=self.load_proprioception,
            skip_based_on_frequency=self.skip_based_on_frequency,
        )

        return dataset

    
    def train_dataloader(self):
        return torch.utils.data.DataLoader(
            self.build_dataset(train=True),
            batch_size=self.batch_size,
            num_workers=0
        )

    def val_dataloader(self):
        if not self.validation:
            return []
        
        return torch.utils.data.DataLoader(
            self.build_dataset(train=False),
            batch_size=self.batch_size,
            num_workers=0
        )