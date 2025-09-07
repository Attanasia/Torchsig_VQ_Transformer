import os
import torch
import numpy as np
from torch.utils.data import Dataset
from tqdm import tqdm
import logging
from torchsig.transforms import ComplexTo2D 

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class Twin_Attack(Dataset):
    def __init__(self, data_ds, classifier_model, attack_type="FGSM", 
                 epsilon=0.01, alpha=0.01, steps=10, transform=None):
        """
        Creates a dataset with (original, attacked, label) triplets
        
        Parameters:
        - data_ds: Original dataset (ModulationsDataset)
        - classifier_model: Model to attack
        - attack_type: "FGSM" or "PGD" (supports both versions)
        - epsilon: Attack strength
        - alpha: PGD step size
        - steps: PGD steps
        - transform: Optional transforms
        """
        super().__init__()
        
        self.dataset = []
        self.classifier_model = classifier_model.to(device).eval()
        self.device = device
        self.epsilon = epsilon
        self.alpha = alpha
        self.steps = steps
        self.attack_type = attack_type
        self.transform = transform

        # Process all samples
        for datapt, label in tqdm(data_ds, desc=f"Generating {attack_type} attacks"):
            try:
                if label == -1:
                    continue  # Skip invalid labels

                # Convert to tensor and add batch dimension
                original_dp = torch.tensor(np.stack([datapt.real, datapt.imag]), 
                                         dtype=torch.float32).to(self.device)
                
                # Apply attack
                if attack_type == "FGSM1":
                    adv_dp = self.fgsm_attack(original_dp.unsqueeze(0), 
                                             torch.tensor([label]).to(device), 
                                             epsilon)
                elif attack_type == "FGSM2":
                    adv_dp = self.fgsm_attack2(original_dp.unsqueeze(0), 
                                              torch.tensor([label]).to(device), 
                                              epsilon)
                elif attack_type == "PGD1":
                    adv_dp = self.pgd_attack(original_dp.unsqueeze(0), 
                                            torch.tensor([label]).to(device), 
                                            epsilon, alpha, steps)
                elif attack_type == "PGD2":
                    adv_dp = self.pgd_attack2(original_dp.unsqueeze(0), 
                                             torch.tensor([label]).to(device), 
                                             epsilon, alpha, steps)
                else:
                    raise ValueError(f"Unknown attack type: {attack_type}")

                # Store (original, attacked, label)
                self.dataset.append((
                    original_dp.cpu().numpy(),  # Original signal
                    adv_dp.squeeze(0).cpu().numpy(),  # Attacked signal
                    label  # Original label
                ))

            except Exception as e:
                logging.error(f"Error processing sample: {e}")
                continue

    def fgsm_attack(self, dp, label, epsilon):
        """Manual FGSM attack preserving phase"""
        if dp.dim() == 3:
            dp = dp.squeeze(0)
        assert dp.shape[0] == 2, f"Expected 2 channels got {dp.shape}"
        
        dp.requires_grad = True
        output = self.classifier_model(dp.unsqueeze(0))
        loss = torch.nn.functional.cross_entropy(output, label)
        
        self.classifier_model.zero_grad()
        loss.backward()
        data_grad = dp.grad.data
        
        grad_I = data_grad[0]
        grad_Q = data_grad[1]

        adv_I = dp[0] + epsilon * grad_I.sign()
        adv_Q = dp[1] + epsilon * grad_I.sign()
        adv_amp = torch.sqrt(adv_I**2 + adv_Q**2)

        phase = torch.atan2(dp[1], dp[0])
        new_I = adv_amp * torch.cos(phase)
        new_Q = adv_amp * torch.sin(phase)

        return torch.stack([new_I, new_Q], dim=0).detach()

    def fgsm_attack2(self, dp, label, epsilon):
        """Standard FGSM attack"""
        if dp.dim() == 3:
            dp = dp.squeeze(0)
        assert dp.shape[0] == 2, f"Expected 2 channels got {dp.shape}"
        
        dp.requires_grad = True
        output = self.classifier_model(dp.unsqueeze(0))
        loss = torch.nn.functional.cross_entropy(output, label)
        
        self.classifier_model.zero_grad()
        loss.backward()
        data_grad = dp.grad.data
        
        grad_I = data_grad[0]
        grad_Q = data_grad[1]

        adv_I = dp[0] + epsilon * grad_I.sign()
        adv_Q = dp[1] + epsilon * grad_Q.sign()
        return torch.stack([adv_I, adv_Q], dim=0).detach()

    def pgd_attack(self, dp, label, epsilon, alpha, steps):
        """Phase-preserving PGD"""
        if dp.dim() == 3:
            dp = dp.squeeze(0)
        assert dp.shape[0] == 2, f"Expected 2 channels got {dp.shape}"
        
        original_dp = dp.detach().clone()
        phase = torch.atan2(original_dp[1], original_dp[0])
        perturbed_dp = original_dp.clone()
        
        for _ in range(steps):
            perturbed_dp.requires_grad = True
            output = self.classifier_model(perturbed_dp.unsqueeze(0))
            loss = torch.nn.functional.cross_entropy(output, label)
            
            self.classifier_model.zero_grad()
            loss.backward()
            data_grad = perturbed_dp.grad

            grad_I = data_grad[0]
            grad_Q = data_grad[1]
            
            adv_I = perturbed_dp[0] + alpha * grad_I.sign()
            adv_Q = perturbed_dp[1] + alpha * grad_Q.sign()
            adv_amp = torch.sqrt(adv_I**2 + adv_Q**2)
            original_amp = torch.sqrt(original_dp[0]**2 + original_dp[1]**2)
            
            amp_diff = torch.clamp(adv_amp-original_amp, -epsilon, epsilon)
            new_amp = original_amp + amp_diff
            
            new_I = new_amp * torch.cos(phase)
            new_Q = new_amp * torch.sin(phase)
            perturbed_dp = torch.stack([new_I, new_Q]).detach()
            
        return perturbed_dp

    def pgd_attack2(self, dp, label, epsilon, alpha, steps):
        """Standard PGD attack"""
        if dp.dim() == 3:
            dp = dp.squeeze(0)
        assert dp.shape[0] == 2, f"Expected 2 channels got {dp.shape}"
        
        original_dp = dp.detach().clone()
        perturbed_dp = original_dp.clone().requires_grad_(True)
        
        for _ in range(steps):
            output = self.classifier_model(perturbed_dp.unsqueeze(0))
            loss = torch.nn.functional.cross_entropy(output, label)
            
            self.classifier_model.zero_grad()
            loss.backward()
            data_grad = perturbed_dp.grad

            perturbed_dp = perturbed_dp + alpha * data_grad.sign()
            dp_diff = perturbed_dp - original_dp
            dp_diff = torch.clamp(dp_diff, -epsilon, epsilon)
            perturbed_dp = (original_dp + dp_diff).detach().requires_grad_(True)
            
        return perturbed_dp.detach()

    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        original, attacked, label = self.dataset[idx]
            
        return original, attacked, label