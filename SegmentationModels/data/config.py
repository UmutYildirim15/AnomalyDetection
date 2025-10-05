import torch

# --- Dataset Settings ---
DATA_DIR = "/Users/umutyildirim/PycharmProjects/SegmentationProject/SegmentationModels/data/hazelnut"   ## For vast.ai --> "/root/hazelnut"
IMG_SIZE = 256
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Training Parameters ---
BATCH_SIZE = 8
NUM_EPOCHS = 50
ALEXNET_AE_NUM_EPOCHS = 150
LEARNING_RATE_AE = 5e-4  # For the Improved Autoencoder
LEARNING_RATE_VAE = 2e-4 # For the Variational Autoencoder
ALEXNET_AE_LEARNING_RATE = 1e-4
LATENT_DIM = 128         # Latent dimension for VAE
BETA = 1.0               # Beta value for VAE KLD Loss weight

# --- Model Save Paths ---
AE_MODEL_PATH = 'improved_ae_final.pth'
VAE_MODEL_PATH = 'best_vae_model.pth'
ALEXNET_MODEL_PATH = 'alexnet.pth'