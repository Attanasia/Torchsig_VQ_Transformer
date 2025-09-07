import os
from tqdm import tqdm
import numpy as np
import torch
import torchsig
from torch.utils.data import Dataset
from torchsig.utils.types import SignalData
from torchsig.datasets.synthetic import DigitalModulationDataset,OFDMDataset
from torchsig.utils.types import SignalDescription
import logging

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

eb_no = False
num_iq_samples = 1024

internal_transformsL2 = Compose(
    [
                    RandomApply(RandomPhaseShift((-1, 1)), 0.9),
                    RandomApply(RandomTimeShift((-32, 32)), 0.9),
                    RandomApply(RandomFrequencyShift((-0.16, 0.16)), 0.7),
                    RandomApply(
                        RayleighFadingChannel((0.05, 0.5), power_delay_profile=(1.0, 0.5, 0.1)),0.5,),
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
    ]
    )

# Then create this class from the dataset with 6 modulations (data_ds)  

# which is going to take datapoint by datapoint from data_ds and create its companion 

# to which the transform is applied (e.g. twin_ds = Mod_Twin_Dataset(data_ds, transform=internal_transformsL2))

class Mod_Twin_Dataset(Dataset):

    def __init__(self, data_ds, transform=None):
        # method will run once when class object is created.
        super(Mod_Twin_Dataset, self).__init__()
        dataset = []
        self.class_name_from_index = {v: k for k, v in data_ds.class_dict.items()} # Reverse the class_dict

        
        for datapt, label in tqdm(data_ds, desc=f"Generating L2 perturbed attacks"):
            datapt2d = np.stack([datapt.real,datapt.imag], axis=0)
            # apply transform on the original
            if transform != None:
               class_name = self.class_name_from_index[label]  
               sigdesc=SignalDescription(class_name = class_name,class_index = label, samples_per_symbol = 2)
                
               newsignal = SignalData(datapt, item_type=np.dtype(np.float64),
                data_type=np.dtype(np.complex128), signal_description = sigdesc)

               second = transform(newsignal)

               secondpt = second.iq_data

            # append to dataset list. 

            # this random list is created once and used in every epoch

            dataset.append((datapt2d, secondpt, label))

        self.dataset = dataset

        self.transform = transform

    def __len__(self):

        return len(self.dataset)


    def __getitem__(self, i):

        return self.dataset[i]  #this will give you both datapoints and label
