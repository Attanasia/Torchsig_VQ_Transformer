import os
import argparse
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.strategies import DDPStrategy
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from utils import TrimSilence, FixLength
# Import your custom datasets and dataloaders
from torch.utils.data import DataLoader
import torchvision.transforms as T
from torchsig.datasets.modulations import ModulationsDataset
import torchsig.transforms as ST
from Dataset.AudioMNISTDataset import AudioMNIST
from Dataset.TorchsigDataset import getDataLoader
# Import the VQVAE models
from src.VQVAE import VQVAE, VQVAE2D


def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def train_vqvae_1d(config):
    """Train the 1D VQVAE model on the ModulationsDataset"""
    print("\n=== Training 1D VQVAE on ModulationsDataset ===")
    
    # Set up dataset
    mod_classes = config['dataset']['mod_classes']
    dl_train, ds_train, dl_test, ds_test, dl_val, ds_val = getDataLoader(
        classes=mod_classes,
        iq_samples=config['dataset']['iq_samples'],
        samples_per_class=config['dataset']['samples_per_class'],
        batch_size=config['training']['batch_size']
    )
    
    # Create VQVAE model
    vqvae_1d = VQVAE(
        in_feat_dim=config['model']['in_feat_dim'],
        hidden_dim=config['model']['hidden_dim'],
        out_feat_dim=config['model']['out_feat_dim'],
        num_res_blocks=config['model']['num_res_blocks'],
        codebook_dim=config['model']['codebook_dim'],
        codebook_slots=config['model']['codebook_slots'],
        KL_coeff=config['model']['kl_coeff'],
        CL_coeff=config['model']['cl_coeff']
    )
    
    # Set up model checkpointing
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_callback = ModelCheckpoint(
        dirpath=f"checkpoints/vqvae_1d_{timestamp}",
        filename="vqvae_1d-{epoch:02d}-{val_loss:.4f}",
        save_top_k=3,
        monitor="val_loss",
        mode="min"
    )
    
    # Set up learning rate monitoring
    lr_monitor = LearningRateMonitor(logging_interval='step')
    
    # Set up logger
    logger = TensorBoardLogger("logs", name=f"vqvae_1d_{timestamp}")
    
    # Set up DDP strategy for multi-GPU training
    ddp_strategy = DDPStrategy(find_unused_parameters=False)
    
    # Set up trainer with multi-GPU configuration
    trainer = pl.Trainer(
        max_epochs=config['training']['epochs'],
        accelerator="gpu",
        devices=config['training']['num_gpus'],
        strategy=ddp_strategy,
        callbacks=[checkpoint_callback, lr_monitor],
        logger=logger,
    )
    
    # Train model
    trainer.fit(vqvae_1d, dl_train, dl_val)
    
    # Test model
    test_result = trainer.test(vqvae_1d, dl_test)
    print(f"Test loss: {test_result}")
    
    # Save model
    torch.save(vqvae_1d.state_dict(), f"models/vqvae_1d_best.pt")
    print(f"Model saved as models/vqvae_1d_best.pt")
    


def train_vqvae_2d(config):
    """Train the 2D VQVAE model on the AudioMNIST dataset"""
    print("\n=== Training 2D VQVAE on AudioMNIST ===")
    
    try:
        # Set up dataset
        transforms = [TrimSilence(5), FixLength(16000)]

        dataset_train = AudioMNIST(
            root=config['dataset']['audio_mnist_path'], 
            transform=T.Compose(transforms),
            reshapeDimensions=tuple(config['dataset']['reshape_dimensions'])
        )
        dataset_val = AudioMNIST(
            root=config['dataset']['audio_mnist_path'], 
            transform=T.Compose(transforms),
            reshapeDimensions=tuple(config['dataset']['reshape_dimensions'])
        )
        dataset_test = AudioMNIST(
            root=config['dataset']['audio_mnist_path'], 
            transform=T.Compose(transforms),
            reshapeDimensions=tuple(config['dataset']['reshape_dimensions'])
        )

        train_size = int(config['dataset']['train_split'] * len(dataset_train))
        val_size = int(config['dataset']['val_split'] * len(dataset_train))
        test_size = len(dataset_train) - train_size - val_size
        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            dataset_train, [train_size, val_size, test_size]
        )
        
        dl_train = DataLoader(train_dataset, batch_size=config['training']['batch_size'], shuffle=True)
        dl_val = DataLoader(val_dataset, batch_size=config['training']['batch_size'], shuffle=False)
        dl_test = DataLoader(test_dataset, batch_size=config['training']['batch_size'], shuffle=False)
    
        # Create VQVAE2D model
        vqvae_2d = VQVAE2D(
            
        )
        
        # Set up model checkpointing
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Set up logger
        logger = TensorBoardLogger("logs", name=f"vqvae_2d_{timestamp}")
        
        # Set up DDP strategy for multi-GPU training
        ddp_strategy = DDPStrategy(find_unused_parameters=False)
        
        # Set up trainer with multi-GPU configuration
        trainer = pl.Trainer(
            max_epochs=config['training']['epochs'],
            accelerator="gpu",
            devices=config['training']['num_gpus'],
            strategy=ddp_strategy,
            logger=logger,
        )
        
        # Train model
        trainer.fit(vqvae_2d, dl_train, dl_val)
        
        # Test model
        test_result = trainer.test(vqvae_2d, dl_test)
        print(f"Test loss: {test_result}")
        
        # Save model
        torch.save(vqvae_2d.state_dict(), f"models/vqvae_2d_best.pt")
        print(f"Model saved as models/vqvae_2d_best.pt")
        
    except Exception as e:
        print(f"Error training 2D VQVAE: {e}")


def main():
    parser = argparse.ArgumentParser(description="Train VQVAE models using configuration files")
    parser.add_argument('--config', type=str, default='configs/default.yaml', help='Path to configuration file')
    parser.add_argument('--model_type', type=str, choices=['1d', '2d', 'both'], 
                        help='Type of model to train (optional, overrides config file choice)')
    args = parser.parse_args()
    
    # Create necessary directories
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("reconstructions", exist_ok=True)
    os.makedirs("configs", exist_ok=True)
    
    # Load configuration
    if not os.path.exists(args.config):
        print(f"Configuration file {args.config} not found. Creating default configurations.")
        create_default_configs()
    
    config = load_config(args.config)
    
    # Determine which model to train (command line argument overrides config)
    model_type = args.model_type if args.model_type else config.get('model_type', 'both')
    
    if model_type == '1d' or model_type == 'both':
        # For 1D VQVAE
        if 'vqvae_1d' in config:
            vqvae_1d_config = config['vqvae_1d']
        else:
            vqvae_1d_config = config  # Use the same config if no specific 1d config
        
        train_vqvae_1d(vqvae_1d_config)
    
    if model_type == '2d' or model_type == 'both':
        # For 2D VQVAE
        if 'vqvae_2d' in config:
            vqvae_2d_config = config['vqvae_2d']
        else:
            vqvae_2d_config = config  # Use the same config if no specific 2d config
        
        train_vqvae_2d(vqvae_2d_config)
    
    print("Training completed!")


def create_default_configs():
    """Create default configuration files"""
    # Default configuration for both models
    default_config = {
        'model_type': 'both',  # Options: '1d', '2d', 'both'
        'vqvae_1d': {
            'model': {
                'in_feat_dim': 2,
                'hidden_dim': 128,
                'out_feat_dim': 2,
                'num_res_blocks': 2,
                'codebook_dim': 64,
                'codebook_slots': 128,
                'kl_coeff': 0.001,
                'cl_coeff': 0.0001
            },
            'dataset': {
                'mod_classes': ['ook', 'bpsk', 'qpsk', '8psk', '16qam', '64qam', '256qam'],
                'iq_samples': 1024,
                'samples_per_class': 1000
            },
            'training': {
                'batch_size': 128,
                'epochs': 20,
                'num_gpus': 2
            }
        },
        'vqvae_2d': {
            'model': {
                'in_feat_dim': 2,
                'hidden_dim': 128,
                'out_feat_dim': 2,
                'num_res_blocks': 2,
                'codebook_dim': 64,
                'codebook_slots': 128,
                'kl_coeff': 0.001,
                'cl_coeff': 0.0001
            },
            'dataset': {
                'audio_mnist_path': './Dataset/Data/',
                'reshape_dimensions': [2, 128, 125],
                'train_split': 0.7,
                'val_split': 0.15
            },
            'training': {
                'batch_size': 128,
                'epochs': 20,
                'num_gpus': 2
            }
        }
    }
    
    # Save default configuration
    with open('configs/default.yaml', 'w') as f:
        yaml.dump(default_config, f, default_flow_style=False)
    
    # Save individual configurations for each model type
    with open('configs/vqvae_1d.yaml', 'w') as f:
        yaml.dump({'model_type': '1d', 'vqvae_1d': default_config['vqvae_1d']}, f, default_flow_style=False)
    
    with open('configs/vqvae_2d.yaml', 'w') as f:
        yaml.dump({'model_type': '2d', 'vqvae_2d': default_config['vqvae_2d']}, f, default_flow_style=False)
    
    print("Default configuration files created in 'configs/' directory")


if __name__ == '__main__':    
    main()