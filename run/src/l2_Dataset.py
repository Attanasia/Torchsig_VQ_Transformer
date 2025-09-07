import torch
import torchsig
import torchsig.transforms as ST
from torchsig.datasets.modulations import ModulationsDataset
from torch.utils.data import DataLoader
from torch.utils.data import random_split  # Import for splitting
import numpy as np
from torch.utils.data import Dataset
from torchsig.utils.types import SignalData, SignalDescription
from tqdm import tqdm

eb_no = False
num_iq_samples = 1024

from torchsig.transforms import (
    Compose,
    IQImbalance,
    Normalize,
    RandomApply,
    RandomFrequencyShift,
    RandomPhaseShift,
    RandomResample,
    RandomTimeShift,
    RayleighFadingChannel,
    TargetSNR,
    ComplexTo2D,
)

from torchsig.transforms.target_transforms import (
    DescToClassIndex,
    DescToClassIndexSNR,
    DescToClassName,
    DescToClassNameSNR,
)
internal_transformsL2 = Compose(
    [
                    RandomApply(RandomPhaseShift((-1, 1)), 0.9),
                    RandomApply(RandomTimeShift((-32, 32)), 0.9),
                    RandomApply(RandomFrequencyShift((-0.16, 0.16)), 0.7),
                    RandomApply(
                        RayleighFadingChannel((0.05, 0.5), power_delay_profile=(1.0, 0.5, 0.1)),
                        0.5,
                    ),
                    RandomApply(
                        IQImbalance(
                            (-3, 3),
                            (-np.pi * 1.0 / 180.0, np.pi * 1.0 / 180.0),
                            (-0.1, 0.1),
                        ),
                        0.9,
                    ),
                    RandomApply(
                        RandomResample((0.75, 1.5), num_iq_samples=num_iq_samples),
                        0.5,
                    ),
                    TargetSNR((-2, 30), eb_no=eb_no),
                    Normalize(norm=np.inf),
                    ComplexTo2D(),
    ])


class Mod_Twin_Dataset(Dataset):
    def __init__(self, data_ds, transform=None):
        # method will run once when class object is created.
        super(Mod_Twin_Dataset, self).__init__()
        dataset = []
        self.class_name_from_index = {
            v: k for k, v in data_ds.class_dict.items()
        }  # Reverse the class_dict

        for datapt, label in tqdm(
            data_ds, desc=f"Generating L2 perturbed attacks"
        ):
            datapt2d = np.stack([datapt.real, datapt.imag], axis=0)
            # apply transform on the original
            if transform is not None:
                class_name = self.class_name_from_index[label]
                sigdesc = SignalDescription(
                    class_name=class_name,
                    class_index=label,
                    samples_per_symbol=2,
                )

                newsignal = SignalData(
                    datapt,
                    item_type=np.dtype(np.float64),
                    data_type=np.dtype(np.complex128),
                    signal_description=sigdesc,
                )

                second = transform(newsignal)
                secondpt = second.iq_data
            else:
                secondpt = datapt2d  # If no transform, keep original

            # append to dataset list.
            # this random list is created once and used in every epoch
            dataset.append((datapt2d, secondpt, label))

        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        return self.dataset[i]  # this will give you both datapoints and label


def getDataLoader(
    classes: list, iq_samples: int, samples_per_class: int, batch_size: int
) -> tuple[DataLoader, Dataset, DataLoader, Dataset, DataLoader, Dataset]:
    """
    Returns data loaders and datasets for train, test, and validation,
    using Mod_Twin_Dataset.

    Args:
        classes (list): List of modulations to generate from the torchsig dataset.
    """
    assert len(classes) > 0, "The 'classes' list cannot be empty."

    # 1. Create the base ModulationsDataset
    base_ds = ModulationsDataset(
        classes=classes,
        use_class_idx=True,
        level=0,
        num_iq_samples=iq_samples,
        num_samples=int(len(classes) * samples_per_class),
        include_snr=False,
    )

    # 2. Create the Mod_Twin_Dataset
    twin_ds = Mod_Twin_Dataset(base_ds, transform=internal_transformsL2)

    # 3. Split the Mod_Twin_Dataset into train, val, and test
    train_size = int(len(twin_ds) * 0.8)  # 80% for training
    val_size = int(len(twin_ds) * 0.1)  # 10% for validation
    test_size = len(twin_ds) - train_size - val_size  # Remaining for test

    ds_train, ds_val, ds_test = random_split(
        twin_ds, [train_size, val_size, test_size]
    )

    # 4. Create DataLoaders from the split datasets
    dl_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True)
    dl_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False)
    dl_test = DataLoader(ds_test, batch_size=batch_size, shuffle=False)

    return dl_train, ds_train, dl_test, ds_test, dl_val, ds_val
