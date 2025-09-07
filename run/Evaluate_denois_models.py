import os
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm  
import matplotlib.pyplot as plot
import numpy as np
import yaml
from src.l2_Dataset import getDataLoader
# Import the VQVAE models
from src.L2_VQVAE import VQVAE

def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config



def compute_metrics(real_dataset_path, fake_dataset_path):
    """
    Compute metrics using Top PR framework for real and fake datasets.

    Parameters:
    - real_dataset_path: Path to the NumPy file containing the real dataset.
    - fake_dataset_path: Path to the NumPy file containing the fake dataset.

    Returns:
    - A dictionary containing fidelity, diversity, and Top_F1 metrics.
    """
    # Load the datasets
    real_data = np.load(real_dataset_path)
    fake_data = np.load(fake_dataset_path)

    # Ensure both datasets are flattened in the signal dimension
    real_data = real_data.reshape(real_data.shape[0], -1)
    fake_data = fake_data.reshape(fake_data.shape[0], -1)

    # Compute metrics using TopPR
    Top_PR = TopPR(
        real_features=real_data,
        fake_features=fake_data,
        alpha=0.1,  # Weight for fidelity and diversity tradeoff
        kernel="cosine",  # Kernel type
        random_proj=True,  # Whether to use random projection
        f1_score=True  # Whether to compute Top_F1
    )

    # Extract the required metrics
    fidelity = Top_PR.get("fidelity")
    diversity = Top_PR.get("diversity")
    top_f1 = Top_PR.get("Top_F1")

    # Print and return the metrics
    print(f"Fidelity: {fidelity}, Diversity: {diversity}, Top_F1: {top_f1}")
    return {"fidelity": fidelity, "diversity": diversity, "Top_F1": top_f1}

def save_torch_dataset_as_numpy(dataset, output_file):
    """
    Save a PyTorch Dataset as a NumPy ndarray.

    Parameters:
    - dataset: A PyTorch Dataset object with tensors to be saved.
    - output_file: Path to save the dataset as a NumPy file.
    """
    # Initialize a list to hold all samples
    all_samples = []
    print("converting dataset to numpy array")
    # Iterate over the dataset to extract tensors
    for i in tqdm(range(len(dataset))):
        # Assuming each sample in the dataset is a tuple (data, label)
        _,sample, _ = dataset[i]  # Extract only the data
        all_samples.append(sample.reshape(2048))  # Flatten and convert to numpy array

    # Convert the list of samples to a NumPy array
    numpy_array = np.array(all_samples)
    print(f"Dataset shape: {numpy_array.shape}")

    # Save the NumPy array to a file
    np.save(output_file, numpy_array)
    print(f"Dataset saved to {output_file}")


def generate_fake_dataset(transformer_model,is_conditional, vqvae_model, output_file, num_labels=6, BOS_TOKEN = 64, samples_per_label=64, batch_size=64, signal_length=1024):
    """
    Generate a fake dataset using a transformer model and save it as a NumPy array.
    
    Parameters:
    - transformer_model: The trained transformer model for sequence generation.
    - vqvae_model: The VQVAE model for decoding generated sequences.
    - output_file: Path to save the final dataset as a NumPy array.
    - num_labels: Number of labels (classes) to generate samples for.
    - samples_per_label: Number of samples to generate for each label.
    - batch_size: Number of samples to generate in parallel for each label.
    - signal_length: Length of the decoded signal for each sample.
    """
    all_samples = []
    steps_per_label = samples_per_label // batch_size
    fake_indices = []
    for label in range(num_labels):
        print(f"Generating data for label {label}...")
        for _ in tqdm(range(steps_per_label)):
            # Create a batch of the same label
            if is_conditional:
                # For conditional models, provide both BOS token and label
                
                new_indices = model.generate(torch.tensor([[BOS_TOKEN, BOS_TOKEN + 1 + label]] * batch_size).to(device), max_new_tokens=512)
                new_indices = new_indices[:,2:]
            else:
                # For unconditional models, only provide BOS token
                new_indices = model.generate(torch.tensor([[BOS_TOKEN]]* batch_size).to(device), max_new_tokens=512)
                new_indices = new_indices[:,1:]

            # Each new indices shape will be (Batch_Size , 512)

            fake_indices.append(new_indices.cpu().numpy()) 
            # Decode the generated indices into signals
            reconstructions = vqvae_model.decode(vqvae_model.codebook.lookup(new_indices))
            
            # Flatten each reconstructed signal and append it to the dataset
            for rec in reconstructions:
                #print(rec.shape)
                all_samples.append(rec.cpu().detach().numpy().flatten())
            print(len(all_samples)) 
            
    # Convert the list of samples into a NumPy array
    final_dataset = np.array(all_samples)
    np.save(output_file,final_dataset)

    print(f"Generated dataset shape: {final_dataset.shape}")
    
    return fake_indices

def plot_codebook_histograms(indices, path, num_classes=6, num_tokens=512):
    """
    Plot histograms of the quantization indices from the VQVAE model.

    Parameters:
    - indices: List of numpy arrays containing the quantization indices
    - path: Path where the histogram plots will be saved
    - num_classes: Number of classes for labeling purposes
    - num_tokens: Number of tokens in the VQVAE's codebook
    """
    os.makedirs(path, exist_ok=True)
    classes = ["4ask", "8pam", "16psk", "32qam_cross", "2fsk", "ofdm-256"]
    
    # Convert indices to numpy array if it isn't already
    indices = np.array(indices)
    
    # Reshape indices to ensure they're properly formatted
    # If indices is a list of arrays, concatenate them first
    if isinstance(indices, list):
        indices = np.concatenate(indices)
    
    # Ensure indices are 2D: (num_samples, sequence_length)
    if indices.ndim > 2:
        indices = indices.reshape(-1, indices.shape[-1])
    
    # Split indices into classes
    samples_per_class = len(indices) // num_classes
    indices_per_class = np.array_split(indices, num_classes)
    
    for i, class_indices in enumerate(indices_per_class):
        plt.figure(figsize=(10, 6))
        # Flatten the indices for plotting
        flat_indices = class_indices.flatten()
        plt.hist(flat_indices, bins=min(64, len(np.unique(flat_indices))), 
                color='blue', alpha=0.7)
        plt.title(f'Histogram for Class: {classes[i]}')
        plt.xlabel('Token Index')
        plt.ylabel('Frequency')
        plt.grid(True)
        
        outputpath = os.path.join(path, f"Histogram_Class_{classes[i]}.png")
        plt.savefig(outputpath)
        plt.close()
        print(f"Saved histogram for class {classes[i]} with shape {class_indices.shape}")



def quantize_dataset(vqvae_model, dataset, batch_size=128):
    """
    Quantize an entire dataset using the VQVAE model and return the indices.

    Parameters:
    - vqvae_model: Pre-trained VQVAE model for quantization.
    - dataset: PyTorch Dataset to be quantized.
    - batch_size: Batch size for processing.

    Returns:
    - A list of quantization indices from the VQVAE model.
    """
    vqvae_model.eval()  # Set model to evaluation mode
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_indices = []

    for _, data, _ in tqdm(dataloader):
        data = data.to(device)  # Ensure data is on the same device as model
        with torch.no_grad():
            indices = vqvae_model.codebook.quantize_indices(vqvae_model.encode(data))
        all_indices.extend(indices.cpu().numpy())  # Move indices to CPU and store

    return np.concatenate(all_indices)


# Define the plotting function
def plot_generated_reconstructions(reconstructions, labels, folder, idx, classes):
    # Create the eval folder if it doesn't exist
    os.makedirs(folder, exist_ok=True)

    # Define the number of subplots based on the number of reconstructions
    n_reconstructions = reconstructions.shape[0]
    cols = 3  # Number of columns in subplot grid
    rows = (n_reconstructions + cols - 1) // cols  # Calculate rows needed
    
    # Create a figure with subplots
    plt.figure(figsize=(18, 6 * rows))  # Adjust the size as needed

    # Plot each reconstruction in a subplot
    for i, rec in enumerate(reconstructions):
        if rec.nelement() == 0:
            continue  # Skip plotting if the tensor is empty
        ax = plt.subplot(rows, cols, i + 1)
        ax.scatter(rec[0].cpu().detach().numpy(), rec[1].cpu().detach().numpy(), label=classes[labels[i]])
        ax.set_title(f'{classes[labels[i]]}')
        ax.set_xlabel('Component 1')
        ax.set_ylabel('Component 2')
        ax.legend()

    # Save the plot
    plt.tight_layout()  # Adjust subplots to fit into the figure area.
    plt.savefig(os.path.join(folder, f'denois_reconstruction_{idx}_labels_0_to_5.png'))
    plt.close()


if __name__ == "__main__":
    # Define the classes
    classes = ["4ask", "8pam", "16psk", "32qam_cross", "2fsk", "ofdm-256"]
    
    # Model paths
    VQVAE_PATH = 'models/l2_vqvae_1d_best.pt'
    
    BOS_TOKEN = 64
    samples_per_class = 2016
    iq_samples = 1024
    device = 'cuda:0'
    config = load_config('configs/l2_vqvae_1d.yaml')
    
    # Create base evaluation folder
    base_eval_folder = 'DenoisEvaluationResults'
    os.makedirs(base_eval_folder, exist_ok=True)

    # Load all models
    model = VQVAE(
        in_feat_dim=config['vqvae_1d']['model']['in_feat_dim'],
        hidden_dim=config['vqvae_1d']['model']['hidden_dim'],
        out_feat_dim=config['vqvae_1d']['model']['out_feat_dim'],
        num_res_blocks=config['vqvae_1d']['model']['num_res_blocks'],
        codebook_dim=config['vqvae_1d']['model']['codebook_dim'],
        codebook_slots=config['vqvae_1d']['model']['codebook_slots'],
        KL_coeff=config['vqvae_1d']['model']['kl_coeff'],
        CL_coeff=config['vqvae_1d']['model']['cl_coeff']
    )
    
    model.load_state_dict(torch.load(VQVAE_PATH))
    model = model.to(device)
    model.eval()
    


    # Load data
    train_dl, ds_train, test_dl, ds_test, val_dl, ds_val = getDataLoader(
        classes=classes,
        iq_samples=iq_samples,
        samples_per_class=samples_per_class,
        batch_size=4
    )

    # Save real dataset if it doesn't exist
    real_dataset_path = "src/Saved_datasets/denoise_test_dataset.npy"
    if not os.path.exists(real_dataset_path):
        save_torch_dataset_as_numpy(ds_test, real_dataset_path)



    # Process test dataset
    test_histogram_path = os.path.join(base_eval_folder, "TestDatasetHistograms")
    indices = quantize_dataset(model, ds_test)
    plot_codebook_histograms(indices, test_histogram_path)