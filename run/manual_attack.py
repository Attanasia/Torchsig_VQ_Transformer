import os
import torch
import numpy as np
import torchattacks
from torch.utils.data import Dataset
from tqdm import tqdm
import logging
from src.Classifier import TorchsigClassifier
from src.Dataset import getDataLoader

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class AttackDataset(Dataset):
    def __init__(self, data_ds, classifier_model, attack_type="FGSM", 
                 epsilon=0.01, alpha=0.001, steps=10):
        super().__init__()
        
        self.dataset = []
        self.classifier_model = classifier_model.to(device).eval()
        self.device = device
        self.epsilon = epsilon
        self.alpha = alpha
        self.steps = steps

        # Process all samples
        for datapt, label in tqdm(data_ds, desc=f"Generating {attack_type} attacks"):
            try:
                if label == -1:
                    continue  # Skip invalid labels

                dp = torch.tensor(datapt).unsqueeze(0).to(self.device)
                label = torch.tensor([label]).to(self.device)
                if attack_type =="FGSM1":
                    adv_dp = self.fgsm_attack1(dp,label,self.epsilon)
                elif attack_type =="FGSM2":
                    adv_dp = self.fgsm_attack2(dp,label,self.epsilon)
                elif attack_type == "PGD1":
                    adv_dp = self.pgd_attack1(dp,label,self.epsilon,self.alpha, self.steps)
                elif attack_type == "PGD":
                    adv_dp = self.pgd_attack2(dp,label,self.epsilon,self.alpha, self.steps)
                else:
                    raise ValueError(f"Unknown attack type: {attack_type}")

                self.dataset.append((adv_dp.squeeze().cpu().numpy(), label.item()))

            except Exception as e:
                logging.error(f"Error processing sample: {e}")
                continue

    def fgsm_attack1(self, dp, label, epsilon):
        """Manual FGSM attack preserving phase"""
        # Enable gradient calculation
        if dp.dim() ==3:
            dp = dp.squeeze(0)
        assert dp.shape[0] ==2, f"Expected 2 channels got {dp.shape}"
        
        dp.requires_grad = True
        # Forward pass
        output = self.classifier_model(dp.unsqueeze(0))
        loss = torch.nn.functional.cross_entropy(output, label)
        
        # Backward pass to get gradients
        self.classifier_model.zero_grad()
        loss.backward()
        data_grad = dp.grad.data
        
        # Split gradient into I and Q components
        grad_I = data_grad[0]
        grad_Q = data_grad[1]

        # FGSM perturbation
        adv_I = dp[0] + epsilon * grad_I.sign()
        adv_Q = dp[1] + epsilon * grad_I.sign()

        # Compute new amplitude
        adv_amp = torch.sqrt(adv_I**2 + adv_Q**2)

        phase = torch.atan2(dp[1], dp[0])
        new_I = adv_amp * torch.cos(phase)
        new_Q = adv_amp * torch.sin(phase)

        adv_dp = torch.stack([new_I, new_Q], dim=0)
        
        return adv_dp.detach()

    def fgsm_attack2(self, dp, label, epsilon):
        """Manual FGSM attack preserving phase"""
        # Enable gradient calculation
        if dp.dim() ==3:
            dp = dp.squeeze(0)
        assert dp.shape[0] ==2, f"Expected 2 channels got {dp.shape}"
        
        dp.requires_grad = True
        # Forward pass
        output = self.classifier_model(dp.unsqueeze(0))
        loss = torch.nn.functional.cross_entropy(output, label)
        
        # Backward pass to get gradients
        self.classifier_model.zero_grad()
        loss.backward()
        data_grad = dp.grad.data
        
        # Split gradient into I and Q components
        grad_I = data_grad[0]
        grad_Q = data_grad[1]

        # FGSM perturbation
        adv_I = dp[0] + epsilon * grad_I.sign()
        adv_Q = dp[1] + epsilon * grad_I.sign()
        adv_dp = torch.stack([adv_I,adv_Q], dim=0).detach()
        return adv_dp

    def pgd_attack1(self, dp, label, epsilon, alpha, steps):
        """Manual PGD attack preserving phase"""
        if dp.dim() ==3:
            dp = dp.squeeze(0)
        assert dp.shape[0] ==2 , f"Expected 2 channels got {dp.shape}"
        original_dp = dp.detach().clone()
        phase = torch.atan2(original_dp[1], original_dp[0])

        perturbed_dp = original_dp.clone()
        
        for _ in range(steps):
            perturbed_dp.requires_grad = True
            
            # Forward pass
            output = self.classifier_model(perturbed_dp.unsqueeze(0))
            loss = torch.nn.functional.cross_entropy(output, label)
            
            # Backward pass
            self.classifier_model.zero_grad()
            loss.backward()
            data_grad = perturbed_dp.grad

            # PGD step
            adv_I = perturbed_dp[0] + alpha *data_grad[0].sign()
            adv_Q = perturbed_dp[1] + alpha *data_grad[1].sign()

            adv_amp = torch.sqrt(adv_I**2 + adv_Q**2)
            original_amp = torch.sqrt(original_dp[0]**2 + original_dp[1]**2)
            amp_diff = torch.clamp(adv_amp-original_amp, min=-epsilon, max=epsilon)
            new_amp = amp_diff + original_amp
            
            new_I = new_amp * torch.cos(phase)
            new_Q = new_amp * torch.sin(phase)

            adv_dp = torch.stack([new_I, new_Q]).detach()
        return adv_dp

    def pgd_attack2(self, dp, label, epsilon, alpha, steps):
        if dp.dim() ==3:
            dp = dp.squeeze(0)
        assert dp.shape[0] ==2 , f"Expected 2 channels got {dp.shape}"
        original_dp = dp.detach().clone()
        
        perturbed_dp = original_dp.clone().requires_grad_(True)
        
        for _ in range(steps):
            # Forward pass
            output = self.classifier_model(perturbed_dp.unsqueeze(0))
            loss = torch.nn.functional.cross_entropy(output, label)
            
            # Backward pass
            self.classifier_model.zero_grad()
            loss.backward()
            data_grad = perturbed_dp.grad

            perturbed_dp = perturbed_dp + alpha * data_grad.sign()
            dp_diff = perturbed_dp -original_dp
            dp_diff = torch.clamp(dp_diff, -epsilon, epsilon)
            perturbed_dp = (original_dp + dp_diff).detach().requires_grad_(True)

        return perturbed_dp.detach()

    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        return self.dataset[idx]
