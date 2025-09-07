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
from torchinfo import summary
import torchsig.transforms as ST

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def quantize_dataset(vqvae_model, dataset, batch_size=128):
    """Quantize both original and attacked samples from dataset"""
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_orig_indices1 = []
    all_orig_indices2 = []
    all_labels = []

    for batch in tqdm(dataloader):
        # Batch contains (original, attacked, label)
        orig_data = batch[0].to(device)
        labels = batch[1].to(device)

        with torch.no_grad():
            # Quantize both versions
            orig_indices1 = vqvae_model.codebook.quantize_indices(
                vqvae_model.encode(orig_data))
            orig_indices2 = vqvae_model.codebook.quantize_indices(
                vqvae_model.encode(orig_data))

        all_orig_indices1.extend(orig_indices1.cpu().numpy())
        all_orig_indices2.extend(orig_indices2.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return (np.stack(all_orig_indices1),
            np.stack(all_orig_indices2),
            np.array(all_labels))

def calculate_hamming_distance(orig_indices, attacked_indices):
    """Calculate the Hamming distance between two sets of indices."""
    return np.sum(orig_indices != attacked_indices)/attacked_indices.size

def calculate_set_distance_all(orig_indices, attacked_indices):
    """Calculate the Hamming distance between two sets of indices."""
    tuple_arr = tuple(map(tuple, orig_indices))
    # Creating a set
    orig_set = set()
    for element in tuple_arr:
        subset = set(element)
        orig_set.update(subset)

    #orig_set = set(orig_indices)
    #attacked_set = set(attacked_indices)
    tuple_arr = tuple(map(tuple, attacked_indices))
    # Creating a set
    attacked_set = set()
    # Adding numpy array to set
    for element in tuple_arr:
        subset = set(element)
        attacked_set.update(subset)

    
    return len(orig_set.symmetric_difference(attacked_set))/len(orig_set.union(attacked_set))

def calculate_set_distance(orig_indices, attacked_indices):
    """Calculate the set distance between two sets of indices."""
    # Creating a set
    orig_set = set(orig_indices)

    # Creating a set
    attacked_set = set(attacked_indices)
    dif=len(orig_set.symmetric_difference(attacked_set))
    return dif/(len(orig_set.union(attacked_set)) +  dif) 

def distance_by_class(twin_dataset, classes, folder, vqvae_model=None):
    os.makedirs(folder, exist_ok=True)
    class_signals = {cls: {'original1': None, 'original2': None} for cls in range(len(classes))}

    # Ensure the model is in evaluation mode and moved to the correct device
    if vqvae_model:
        vqvae_model = vqvae_model.to(device).eval()

    for original, attacked, label in tqdm(twin_dataset):
        label_idx = int(label)

        if class_signals[label_idx]['original1'] is not None and class_signals[label_idx]['original2'] is not None:
            continue

        # Convert numpy arrays to torch tensors and add batch dimension
        original_tensor = torch.from_numpy(original).unsqueeze(0).float().to(device)
        #attacked_tensor = torch.from_numpy(attacked).unsqueeze(0).float().to(device)

        if vqvae_model:
            with torch.no_grad():
                original_tensor1 = vqvae_model.reconstruct(original_tensor)
                original_tensor2 = vqvae_model.reconstruct(original_tensor)
        # Store the first sample for each class
        class_signals[label_idx]['original1'] = original_tensor1.squeeze(0).cpu().numpy()
        class_signals[label_idx]['original2'] = original_tensor2.squeeze(0).cpu().numpy()

    for cls_idx in range(len(classes)):
        if class_signals[cls_idx]['original1'] is None:
            continue
        original1 = class_signals[cls_idx]['original1']
        original2 = class_signals[cls_idx]['original2']

        plt.figure(figsize = (12,6))

        #Original constellation
        ax1 = plt.subplot(1, 2, 1)
        ax1.scatter(original[0], original[1], alpha=0.7)
        ax1.set_title(f'{classes[cls_idx]} - Original')
        ax1.set_xlabel('Component 1')
        ax1.set_ylabel('Component 2')

        ax2 = plt.subplot(1, 2, 2)
        scatter = ax2.scatter(attacked[0], attacked[1], alpha=0.7, label=f'$\\epsilon$ = {epsilon}')
        attack_title = f'{classes[cls_idx]} - Attacked ({attack_type}'
        if steps is not None:
            attack_title += f', Steps: {steps}'
        attack_title += ')'
        ax2.set_title(attack_title)
        ax2.set_xlabel('Component 1')
        ax2.set_ylabel('Component 2')
        ax2.legend(loc='upper right')

        plt.tight_layout()
        filename = f"{epsilon}{attack_type.lower()}_{classes[cls_idx].lower().replace('-', '')}_constellationpair.png"
        plt.savefig(os.path.join(folder, filename))
        plt.close()



if __name__ == "__main__":
    classes = ["4ask","8pam","16psk","32qam_cross","2fsk","ofdm-256"]
    num_classes = len(classes)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    data_transform = ST.Compose([
        ST.ComplexTo2D(),
    ])
    data_ds = ModulationsDataset(
        classes= classes,
        use_class_idx=True,
        level=0,
        num_iq_samples=1024,
        num_samples=6000,
        include_snr=False,
        transform=data_transform
    )

    train_size = int(0.8 * len(data_ds))
    val_size = len(data_ds) - train_size
    train_dataset, val_dataset = random_split(data_ds, [train_size, val_size])

    # Create DataLoaders
    dl_train = DataLoader(train_dataset, batch_size=32, shuffle=True)
    dl_val = DataLoader(val_dataset, batch_size=32, shuffle=False)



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
    summary(vqvae_model, input_size=(1, 2, 1024), row_settings=("depth", "ascii_only"))
    vqvae_path = './saved_models/vqvae_1d_best.pt'
    try:
        vqvae_model.load_state_dict(torch.load(vqvae_path))
        print(f"Loaded vqvae from {vqvae_path}")
    except Exception as e:
        print(f"Error loading vqvae: {e}")
        exit(1)

    attack_configurations = [
        {"attack_type": "none", "epsilons": [0.06, 0.1, 0.3]}
    ]

    output_folder = "SignalPlots"
    constellation_folder = os.path.join(output_folder, "constellations") # Create a subfolder for constellations
    os.makedirs(constellation_folder, exist_ok=True)
    hamming_file_path = os.path.join(constellation_folder, "hamming_distances_originals.txt") # Path for the hamming distances
    with open(hamming_file_path, "a") as f:
        f.write(f"Epsilon, Attack Type, Class, Hamming Distance, Set Distance\n")
    for config in attack_configurations:
        attack_type = config["attack_type"]
        epsilon = 0

        # Quantize the dataset
        orig_indices, attacked_indices, labels = quantize_dataset(vqvae_model, data_ds)

        # Calculate and save Hamming distances.
        with open(hamming_file_path, "a") as f:
            for class_idx, class_name in enumerate(classes):
                class_mask = labels == class_idx
                orig_class_indices = orig_indices[class_mask]
                attacked_class_indices = attacked_indices[class_mask]
                #hamming_distance = calculate_hamming_distance(orig_class_indices, attacked_class_indices)
                hamming_distance=0
                for i in range(len(orig_class_indices)):
                    hamming_distance += calculate_hamming_distance(orig_class_indices[i], attacked_class_indices[i])
                hamming_distance = hamming_distance/len(orig_class_indices)
                set_distance=0
                for i in range(len(orig_class_indices)):
                    set_distance += calculate_set_distance(orig_class_indices[i], attacked_class_indices[i])
                set_distance = set_distance/len(orig_class_indices)
                #f.write(f"Epsilon: {epsilon}, Attack Type: {attack_type}, Class: {class_name}, Hamming Distance: {hamming_distance}, Set Distance: {set_distance}\n")
                f.write(f"{epsilon},  {attack_type}, {class_name}, {hamming_distance}, {set_distance}\n")
            print(f"Hamming distances saved to {hamming_file_path}")



    print("\nOriginal-to-original distances calculated and saved!")

