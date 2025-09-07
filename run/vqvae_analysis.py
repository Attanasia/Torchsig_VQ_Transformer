import os
import torch
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np
from src.VQVAE import VQVAE
from scipy.spatial.distance import cosine  
from src.Classifier import TorchsigClassifier
from twin_attack import Twin_Attack
from src.Dataset import getDataLoader
from torchsig.datasets.modulations import ModulationsDataset

def quantize_dataset(vqvae_model, dataset, batch_size=128):
    """Quantize both original and attacked samples from dataset"""
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_orig_indices = []
    all_attacked_indices = []
    all_labels = []
    
    for batch in tqdm(dataloader):
        # Batch contains (original, attacked, label)
        orig_data = batch[0].to(device)
        attacked_data = batch[1].to(device)
        labels = batch[2].to(device)
        
        with torch.no_grad():
            # Quantize both versions
            orig_indices = vqvae_model.codebook.quantize_indices(
                vqvae_model.encode(orig_data))
            attacked_indices = vqvae_model.codebook.quantize_indices(
                vqvae_model.encode(attacked_data))
            
        all_orig_indices.extend(orig_indices.cpu().numpy())
        all_attacked_indices.extend(attacked_indices.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    return (np.stack(all_orig_indices), 
            np.stack(all_attacked_indices),
            np.array(all_labels))

def plot_comparative_histograms(orig_indices, attacked_indices, labels, path):
    """Plot side-by-side histograms for original vs attacked"""
    os.makedirs(path, exist_ok=True)
    
    for class_idx, class_name in enumerate(classes):
        # Filter indices for this class
        class_mask = labels == class_idx
        orig_class = orig_indices[class_mask]
        attacked_class = attacked_indices[class_mask]
        
        plt.figure(figsize=(12, 6))
        
        # Original histogram
        plt.subplot(121)
        plt.hist(orig_class.flatten(), bins=64, alpha=0.7, density=True)
        plt.title(f'Original - {class_name}')
        plt.xlabel('Codebook Index')
        plt.ylabel('Frequency')
        plt.ylim(0, 0.06)
        
        # Attacked histogram
        plt.subplot(122)
        plt.hist(attacked_class.flatten(), bins=64, alpha=0.7, density=True)
        plt.title(f'Attacked - {class_name}')
        plt.xlabel('Codebook Index')
        plt.ylim(0, 0.06)
        
        plt.tight_layout()
        plt.savefig(os.path.join(path, f'comparison_{class_name}.png'))
        plt.close()

def analyze_latent_changes(orig_indices, attacked_indices, labels):
    """Detailed analysis of latent space changes"""
    results = {}
    
    for class_idx, class_name in enumerate(classes):
        mask = labels == class_idx
        orig_class = orig_indices[mask]
        attacked_class = attacked_indices[mask]
        
        # Calculate change statistics
        changes = orig_class != attacked_class
        change_rate = np.mean(changes)
        
        # Most affected codebook indices
        flat_orig = orig_class.flatten()
        flat_attacked = attacked_class.flatten()
        changed_indices = flat_attacked[flat_orig != flat_attacked]
        unique, counts = np.unique(changed_indices, return_counts=True)
        
        results[class_name] = {
            'change_rate': change_rate,
            'hamming': np.sum(changes)
        }
    
    return results

if __name__ == "__main__":
    classes= ["4ask","8pam","16psk","32qam_cross","2fsk","ofdm-256"]
    num_classes = len(classes)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    data_ds = ModulationsDataset(
        classes= classes,
        use_class_idx=True,
        level=0,
        num_iq_samples=1024,
        num_samples=6000,
        include_snr=False,
        transform=None
    )
        
    train_size = int(0.8 * len(data_ds))
    val_size = len(data_ds) - train_size
    train_dataset, val_dataset = random_split(data_ds, [train_size, val_size])
    
    # Create DataLoaders
    dl_train = DataLoader(train_dataset, batch_size=32, shuffle=True)
    dl_val = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # Load classifier
    classifier = TorchsigClassifier(
        train_dl=dl_train,
        val_dl=dl_val,
        num_classes = len(classes),
        learning_rate = 0.001
    ).to(device)
    classifier_path = './saved_models/torchsig_classifier.pt'
    try:
        classifier.load_state_dict(torch.load(classifier_path))
        print(f"Loaded classifier from {classifier_path}")
    except Exception as e:
        print(f"Error loading classifier: {e}")
        exit(1) 

    vqvae_model = VQVAE(
        in_feat_dim=2,
        hidden_dim=128,
        out_feat_dim=2,
        num_res_blocks=2,
        codebook_dim=64,
        codebook_slots=128,
        KL_coeff=0.001,
        CL_coeff=0.0001
    ).to(device)   
    
    vqvae_path = './saved_models/vqvae_1d_best.pt'
    try:
        vqvae_model.load_state_dict(torch.load(vqvae_path))
        print(f"Loaded vqvae from {vqvae_path}")
    except Exception as e:
        print(f"Error loading vqvae: {e}")
        exit(1)
        
    attacked_ds = Twin_Attack(
    data_ds=data_ds,
    classifier_model=classifier,
    attack_type="FGSM",
    epsilon=0.1
    )
     
    # Quantize both versions together
    print("Quantizing dataset...")
    orig_indices, attacked_indices, labels = quantize_dataset(vqvae_model, attacked_ds)
    
    # Plot comparative histograms
    print("Plotting histograms...")
    plot_comparative_histograms(orig_indices, attacked_indices, labels, "0.1_fgsm_histograms")
    
    # Detailed analysis
    print("Analyzing latent changes...")
    results = analyze_latent_changes(orig_indices, attacked_indices, labels)
    
    # Print results
    for class_name, stats in results.items():
        print(f"\n{class_name}:")
        print(f"  Change rate: {stats['change_rate']:.2%}")
        print(f"  Hamming distance: {stats['hamming']}")
    
    # Overall statistics
    total_changes = np.sum(orig_indices != attacked_indices)
    total_possible = orig_indices.size
    print(f"\nOverall change rate: {total_changes/total_possible:.2%}")