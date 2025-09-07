import os
import torch
import numpy as np
from manual_attack import AttackDataset
from torchsig.datasets.modulations import ModulationsDataset
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from src.Dataset import getDataLoader
from src.Classifier import TorchsigClassifier
from src.VQVAE import VQVAE
import itertools

recon_data = []

def plot_confusion_matrix_custom(cm, classes, normalize=True, title='Confusion Matrix', cmap=plt.cm.Blues, epsilon=None):
    """
    This function prints and plots the confusion matrix.
    Normalization can be applied by setting `normalize=True`.
    """
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title, fontsize=20)
    cbar = plt.colorbar()
    cbar.ax.tick_params(labelsize=20)
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45, fontsize=20)
    plt.yticks(tick_marks, classes, fontsize=20)

    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black",
                 fontsize=20)

    plt.ylabel('True label', fontsize=20)
    plt.xlabel('Predicted label', fontsize=20)
    plt.tight_layout()

def eval_classifier(classes: list, classifier, dataset=None, vqvae_model=None, adv_dataset=None, attack_type=None, epsilon=None, is_reconstruction=False):
    accuracies = []
    classifier.to(device).eval()

    signals = []
    if vqvae_model is not None:
        vqvae_model.to(device).eval()
        if adv_dataset is not None:
            for i in range(len(adv_dataset)):
                input_data = torch.from_numpy(adv_dataset[i][0]).float().to(device).unsqueeze(0)
                reconstructed = vqvae_model.reconstruct(input_data)
                signals.append((reconstructed.squeeze(0).cpu().numpy(), adv_dataset[i][1]))
                if is_reconstruction:
                    recon_data.append(reconstructed.squeeze(0).cpu().numpy())
        elif dataset is not None:
            for i in range(len(dataset)):
                input_data = torch.from_numpy(dataset[i][0]).float().to(device).unsqueeze(0)
                reconstructed = vqvae_model.reconstruct(input_data)
                signals.append((reconstructed.squeeze(0).cpu().numpy(), dataset[i][1]))
                if is_reconstruction:
                    recon_data.append(reconstructed.squeeze(0).cpu().numpy())
    elif dataset is not None:
        signals = [(dataset[i][0], dataset[i][1]) for i in range(len(dataset))]
    elif adv_dataset is not None:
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

    # Create confusion matrix
    cm = confusion_matrix(y_true, y_preds)

    # Create evaluation directory if it doesn't exist
    os.makedirs("./SignalPlots/confusion_matrices", exist_ok=True)

    print(f"Accuracy: {acc * 100:.2f}%")
    # Plot confusion matrix
    if vqvae_model is not None:
        title = f"{epsilon:.2f} {attack_type} {'Reconstruction' if is_reconstruction else 'Attacked'} Confusion Matrix\nTotal Accuracy: {acc * 100:.2f}%"
        filename = f"./SignalPlots/confusion_matrices/{epsilon:.2f}{attack_type.lower()}_{'recon' if is_reconstruction else 'attack'}_cm.png"
    else:
        title = f"{epsilon:.2f} {attack_type} Attacked Confusion Matrix\nTotal Accuracy: {acc * 100:.2f}%"
        filename = f"./SignalPlots/confusion_matrices/{epsilon:.2f}{attack_type.lower()}_attack_cm.png"

    plt.figure(figsize=(10, 10))
    plot_confusion_matrix_custom(cm, classes=classes, normalize=True, title=title, epsilon=epsilon)
    plt.savefig(filename)
    plt.close()

    print("\nClassification Report:")
    print(classification_report(y_true, y_preds, target_names=classes))

    return acc * 100

def plot_accuracy_vs_epsilon(results, title="Overall Accuracy vs. Epsilon", save_path="./SignalPlots/overall_accuracy_vs_epsilon2.png"):
    """Plots accuracy vs. epsilon for different attack types and their reconstructions."""
    plt.figure(figsize=(12, 7))
    # Define colors and marker styles
    attack_colors = ['b', 'g', 'r']  # Colors for attacks
    recon_colors = ['b', 'g', 'r'] # Same colors for reconstructions
    attack_markers = ['o']  # Circle for attacks
    recon_markers = ['s']  # Square for reconstructions
    linestyles = ['-', '--'] # Solid and dashed
    linewidth=2.5


    for i, (label, epsilons_accuracies) in enumerate(results.items()):
        epsilons = sorted(epsilons_accuracies.keys())
        accuracies = [epsilons_accuracies[eps] for eps in epsilons]
        if "Reconstructed" in label:
          attack_type = label.replace(" Reconstructed","")
          attack_index = list(attack_epsilons.keys()).index(attack_type)
          plt.plot(epsilons, accuracies, marker=recon_markers[0], linestyle=linestyles[1], color=recon_colors[attack_index], label=label, markersize=14)
        else:
          attack_index = list(attack_epsilons.keys()).index(label.replace(" Attacked",""))
          plt.plot(epsilons, accuracies, marker=attack_markers[0], linestyle=linestyles[0], color=attack_colors[attack_index], label=label, markersize=14)

    plt.xlabel("Epsilon ($\\epsilon$)", fontsize=20)
    plt.ylabel("Accuracy (%)", fontsize=20)
    plt.title(title, fontsize=20)
    plt.legend(fontsize=20)
    plt.grid(True)
    plt.yticks(np.arange(0, 101, 10), fontsize=20)
    plt.xticks(fontsize=20)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Accuracy vs. Epsilon plot saved to: {save_path}")

if __name__ == "__main__":
    # Configuration
    classes = ["4ask", "8pam", "16psk", "32qam_cross", "2fsk", "ofdm-256"]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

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

    attack_epsilons = {
        "FGSM1": [0.01,0.05,0.1,0.15,0.2],
        "FGSM2": [0.01,0.05,0.1,0.15,0.2],
        "PGD": [0.01,0.05,0.1,0.15,0.2]
    }

    all_results = {}

    for attack_type, epsilons in attack_epsilons.items():
        print(f"\n--- Evaluating {attack_type} Attacks and Reconstructions ---")
        attack_results = {}
        recon_results = {}
        for epsilon in epsilons:
            print(f"\nCreating Adversarial attack dataset for {attack_type} with epsilon = {epsilon}...")
            if "PGD" in attack_type:
                steps = 10
                alpha = epsilon / 4
                attacked_dataset = AttackDataset(
                    data_ds=ds_test,
                    classifier_model=classifier,
                    attack_type=attack_type,
                    epsilon=epsilon,
                    steps=steps,
                    alpha=alpha
                )
            else:
                attacked_dataset = AttackDataset(
                    data_ds=ds_test,
                    classifier_model=classifier,
                    attack_type=attack_type,
                    epsilon=epsilon
                )

            print(f"\nEvaluating {attack_type} attacked signals (epsilon = {epsilon}):")
            attacked_acc = eval_classifier(classes, classifier, adv_dataset=attacked_dataset, attack_type=attack_type, epsilon=epsilon)
            attack_results[epsilon] = attacked_acc

            print(f"\nEvaluating VQ-VAE reconstructions of {attack_type} attacked signals (epsilon = {epsilon}):")
            attacked_vqvae_acc = eval_classifier(classes, classifier, adv_dataset=attacked_dataset, vqvae_model=vqvae_model, attack_type=attack_type, epsilon=epsilon, is_reconstruction=True)
            recon_results[epsilon] = attacked_vqvae_acc

        all_results[f"{attack_type} Attacked"] = attack_results
        all_results[f"{attack_type} Reconstructed"] = recon_results

    # Plot accuracy vs. epsilon
    plot_accuracy_vs_epsilon(all_results, title="Overall Accuracy vs. Epsilon")

    plotted_labels = set()
    classes_to_plot = 6
    plotted = 0

    # The signal plotting part remains the same, but it will only run for the last attack type and epsilon
    # if you don't reset the attacked_dataset inside the loop. If you need signal plots for each attack/epsilon,
    # you should move this block inside the epsilon loop.
    recon_data = [] # Reset recon_data here if you want it fresh for the last attack
    print("\nPlotting example signals (using the last evaluated attack)...")
    for i in range(len(ds_test)):
        original, label = ds_test[i]
        attacked, _ = attacked_dataset[i] # Using the last generated attacked dataset
        input_data = torch.from_numpy(attacked).float().unsqueeze(0).to(device)
        reconstructed = vqvae_model.reconstruct(input_data).squeeze(0).cpu().numpy()
        recon_data.append(reconstructed)

        if label not in plotted_labels:
            class_name = classes[label].replace(" ", "_")
            filename = f"SignalPlots/class_{label}_{class_name}.png"
            #plot_signals(original, attacked, reconstructed, label, classes, save_path= filename)
            plotted_labels.add(label)
            plotted += 1

        if plotted >= classes_to_plot:
            break
