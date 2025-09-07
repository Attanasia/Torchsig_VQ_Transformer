import os
import torch
import numpy as np
import torchattacks
from torch.utils.data import Dataset
from tqdm import tqdm
import logging
from src.Classifier import TorchsigClassifier
from torchsig.datasets.synthetic import DigitalModulationDataset, OFDMDataset
from torchsig.datasets.modulations import ModulationsDataset
from src.Dataset import getDataLoader

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class AttackDataset(Dataset):
    def __init__(self, data_ds, classifier_model, attack_type="FGSM", 
                 epsilon=0.01, alpha=0.001, steps=10):
        super().__init__()
        
        self.dataset = []
        self.classifier_model = classifier_model.eval()
        self.device = device
        
        # Setup attack
        if attack_type == "FGSM":
            self.attack = torchattacks.FGSM(classifier_model, eps=epsilon)
        elif attack_type == "PGD":
            self.attack = torchattacks.PGD(classifier_model, eps=epsilon, 
                                         alpha=alpha, steps=steps)
        else:
            raise ValueError(f"Unknown attack type: {attack_type}")
        
        # Process all samples
        for datapt, label in tqdm(data_ds, desc=f"Generating {attack_type} attacks"):
            try:
                if label == -1:
                    continue  # Skip invalid labels

                I = datapt[0]
                Q = datapt[1]
                #Compute amplitude and phase 
                A = np.sqrt(I**2 + Q**2)
                phase = np.arctan2(Q,I)

                A_input = torch.tensor(np.stack([A,np.zeros_like(A)]), dtype=torch.float32).unsqueeze(0).to(self.device) #classifier configured for 2channel input 
                #Apply attack on amplitude only 
                A_adv = self.attack(A_input, torch.tensor([label]).to(self.device))
                
                #Reconstruct I and Q from attacked amplitude and original phase 
                I_adv = A_adv[0,0].cpu().numpy() * np.cos(phase)
                Q_adv = A_adv[0,1].cpu().numpy() * np.sin(phase)

                #Stack into final adversarial input
                adv_input = np.stack([I_adv, Q_adv])
                self.dataset.append((adv_input, label))

                
            except Exception as e:
                logging.error(f"Error processing sample: {e}")
                continue
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        return self.dataset[idx]
