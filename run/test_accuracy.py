import os
import torch
import numpy as np
from manual_attack import AttackDataset
from torchsig.datasets.modulations import ModulationsDataset
from tqdm import tqdm
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
from src.Dataset import getDataLoader
from src.Classifier import TorchsigClassifier
from src.VQVAE import VQVAE
from torchsig.utils.cm_plotter import plot_confusion_matrix

recon_data = []

def plot_signals(original, attacked, reconstructed, label, classes, save_path=None):
    """Plots original, attacked, and reconstructed signals """
    fig, axes = plt.subplots(3, 2, figsize=(15, 10))
    fig.suptitle(f"Signal Comparison (Label: {classes[label]})", fontsize=16)

    # Original Signal
    axes[0, 0].plot(original[0], label='I (Original)')
    axes[0, 0].plot(original[1], label='Q (Original)')
    axes[0, 0].set_title("Original Signal")
    axes[0, 0].legend()

    axes[0, 1].plot(original[0], original[1])
    axes[0, 1].set_title("Original IQ Plane")

    # Attacked Signal
    axes[1, 0].plot(attacked[0], label='I (Attacked)', color='red')
    axes[1, 0].plot(attacked[1], label='Q (Attacked)', color='orange')
    axes[1, 0].set_title("Attacked Signal (FGSM/PGD)")
    axes[1, 0].legend()

    axes[1, 1].plot(attacked[0], attacked[1], color='red')
    axes[1, 1].set_title("Attacked IQ Plane")

    # Reconstructed Signal (VQVAE)
    axes[2, 0].plot(reconstructed[0], label='I (Reconstructed)', color='green')
    axes[2, 0].plot(reconstructed[1], label='Q (Reconstructed)', color='yellow')
    axes[2, 0].set_title("VQVAE Reconstructed")
    axes[2, 0].legend()

    axes[2, 1].plot(reconstructed[0], reconstructed[1], color='green')
    axes[2, 1].set_title("Reconstructed IQ Plane")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.close()
    
def eval_classifier(classes: list, classifier, dataset=None, vqvae_model=None, adv_dataset=None):
    accuracies = []
    classifier.to(device).eval()
    
    if vqvae_model is not None:
        vqvae_model.to(device).eval()
        # Generate reconstructed signals
        signals = []
        if dataset is not None:
            for i in range(len(dataset)):
                input_data = torch.from_numpy(dataset[i][0]).float().to(device)
                # Add batch dimension if needed
                if len(input_data.shape) == 2:
                    input_data = input_data.unsqueeze(0)
                reconstructed = vqvae_model.reconstruct(input_data)
                signals.append((reconstructed.squeeze(0).cpu().numpy(), dataset[i][1]))
        else: 
            for i in range (len(adv_dataset)):
                input_data=torch.from_numpy(adv_dataset[i][0]).float().to(device)
                if len(input_data.shape)==2:
                    input_data = input_data.unsqueeze(0)                           
                reconstructed = vqvae_model.reconstruct(input_data)
                signals.append((reconstructed.squeeze(0).cpu().numpy(),adv_dataset[i][1]))
                recon_data.append(reconstructed.squeeze(0).cpu().numpy())

    elif vqvae_model is None and dataset is not None:
        # Use original signals
        signals = [(dataset[i][0], dataset[i][1]) for i in range(len(dataset))]

    else:
        signals = [(adv_dataset[i][0], adv_dataset[i][1]) for i in range(len(adv_dataset))]

    y_preds = np.zeros(len(signals))
    y_true = np.zeros(len(signals))

    for i, (data,label) in tqdm(enumerate(signals)):
        test_x = torch.from_numpy(data).float().unsqueeze(0).to(device)
        output = classifier(test_x)
        pred_label = output.argmax(dim=1, keepdim=True)
        y_preds[i] = pred_label.item()
        y_true[i] = label

    acc = (y_preds == y_true).sum().item() / len(signals)
    accuracies.append(acc * 100)
    
    # Create evaluation directory if it doesn't exist
    os.makedirs("./SignalPlots", exist_ok=True)

    print(f"Accuracy: {acc * 100:.2f}%")
    # Plot confusion matrix
    plot_confusion_matrix(
        y_true,
        y_preds,
        classes=classes,
        normalize=True,
        title="Confusion Matrix\nTotal Accuracy: {:.2f}%".format(acc * 100),
        text=False,
        rotate_x_text=60,
        figsize=(10, 10)
    )
    
    # Save confusion matrix with appropriate name
    if vqvae_model is not None:
        confusion_matrix_path = "./SignalPlots/AttackedReconstruction_Confusion_Matrix.png"
    else:
        confusion_matrix_path = "./SignalPlots/Attacked_Confusion_Matrix.png"
    
    plt.savefig(confusion_matrix_path)
    plt.close()
    
    print("\nClassification Report:")
    print(classification_report(y_true, y_preds, target_names=classes))
    
    return accuracies

if __name__ == "__main__":
    # Configuration
    classes = ["4ask", "8pam", "16psk", "32qam_cross", "2fsk", "ofdm-256"]
    device = 'cuda:0' 

    # Load data
    print("Loading dataset...")
    dl_train, ds_train, dl_test, ds_test, dl_val, ds_val = getDataLoader(
        classes=classes,
        iq_samples=1024,
        samples_per_class=2000,
        batch_size=4
    )
    
    # Load models
    print("Loading models...")
    classifier = TorchsigClassifier(
        train_dl=dl_train,
        val_dl=dl_val,
        num_classes = len(classes),
        learning_rate = 0.001
    )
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
    )    
    vqvae_path = './saved_models/vqvae_1d_best.pt'
    try:
        vqvae_model.load_state_dict(torch.load(vqvae_path))
        print(f"Loaded vqvae from {vqvae_path}")
    except Exception as e:
        print(f"Error loading vqvae: {e}")
        exit(1)

    #Create adversarial dataset 
    print("Creating Adversarial attack dataset...")
    attacked_dataset = AttackDataset(
    data_ds=ds_test,
    classifier_model=classifier,
    attack_type="PGD1",
    epsilon=0.3,
    alpha=0.075,
    steps=10
    )
    
    # Evaluate signals
    print("\nEvaluating original signals:")
    orig_acc = eval_classifier(classes, classifier, dataset=ds_test)
    
    print("\nEvaluating original reconstructed signals:")
    orig_vqvae_acc = eval_classifier(classes, classifier, dataset=ds_test, vqvae_model=vqvae_model)

    print("Evaluating on attacked signals...")
    attacked_acc = eval_classifier(classes, classifier, adv_dataset=attacked_dataset)
    
    print("Evaluating on VQ-VAE reconstructions of attacked signals...")
    attacked_vqvae_acc = eval_classifier(classes, classifier,adv_dataset=attacked_dataset, vqvae_model=vqvae_model)
    
    print(f"Original Accuracy: {orig_acc}")
    print(f"Original VQVAE Reconstruction Accuracy: {orig_vqvae_acc}")
    print(f"Attacked Accuracy: {attacked_acc}")
    print(f"Attacked VQVAE Reconstruction Accuracy: {attacked_vqvae_acc}")
    

    plotted_labels = set()
    classes_to_plot = 6
    plotted = 0

    for i in range(len(ds_test)):
        original, label = ds_test[i]             # Original signal and label
        attacked, _ = attacked_dataset[i]             # Attacked signal
        reconstructed = recon_data[i]            # Reconstructed signal (same shape)

        if label not in plotted_labels:
            class_name = classes[label].replace(" ", "_")
            filename = f"SignalPlots/class_{label}_{class_name}.png"
            plot_signals(original, attacked, reconstructed, label, classes, save_path= filename)
            plotted_labels.add(label)
            plotted += 1

        if plotted >= classes_to_plot:
            break