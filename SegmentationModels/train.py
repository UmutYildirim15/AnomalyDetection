import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR, CosineAnnealingLR
from sklearn.metrics import (roc_auc_score, accuracy_score, precision_score,
                             recall_score, precision_recall_curve)
from SegmentationModels.data import config
from SegmentationModels.data.dataset import MVTecDataset
from SegmentationModels.models.improved_autoencoder_model import ImprovedAutoencoder
from SegmentationModels.models.variational_autoencoder_model import VariationalAutoencoder, vae_loss_function
from SegmentationModels.models.alexnet_ae_model import AlexNetAE


def ssim(img1, img2, window_size=11):
    img1 = (img1 + 1) / 2  ## Models preprocessed to work between [-1, 1] but ssim works btw [0, 1] so add 1.
    img2 = (img2 + 1) / 2
    C1, C2 = (0.01 * 1) ** 2, (0.03 * 1) ** 2
    window = torch.ones(1, 1, window_size, window_size, device=img1.device) / (window_size ** 2)
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=1)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=1)
    mu1_sq, mu2_sq, mu1_mu2 = mu1.pow(2), mu2.pow(2), mu1 * mu2
    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=1) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=1) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=1) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map, ssim_map.mean()

def calculate_optimal_threshold(scores, labels):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    # Add a small epsilon to avoid division by zero
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
    best_threshold_idx = np.argmax(f1_scores)
    return thresholds[best_threshold_idx], f1_scores[best_threshold_idx]


def train_alexnet_ae(model, train_loader):
    """Training loop specifically for the AlexNetAE model."""
    print("Training started (AlexNetAE)...")
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.ALEXNET_AE_LEARNING_RATE, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, 'min', patience=10, factor=0.5, verbose=True)
    best_loss = float('inf')

    for epoch in range(config.ALEXNET_AE_NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        for images, _, _, _ in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config.ALEXNET_AE_NUM_EPOCHS}"):
            images = images.to(config.DEVICE)
            outputs = model(images)
            loss = criterion(outputs, images)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
        epoch_loss = running_loss / len(train_loader.dataset)
        scheduler.step(epoch_loss)
        print(f"Epoch [{epoch + 1}], Loss: {epoch_loss:.6f}")
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.state_dict(), config.ALEXNET_MODEL_PATH)
            print(f"--> New best model saved. Loss: {best_loss:.6f}")
    print("Training completed.")


def evaluate_alexnet_ae(model, test_loader):
    ## Evaluation loop specifically for the AlexNetAE model, using SSIM and L2 scores.
    model.eval()
    data = {'labels': [], 'ssim_scores': [], 'l2_scores': [], 'originals': [], 'recons': [], 'ssim_maps': []}
    with torch.no_grad():
        for images, _, labels, originals in tqdm(test_loader, desc="Evaluating AlexNetAE"):
            images_dev = images.to(config.DEVICE)
            recon_dev = model(images_dev)
            for i in range(images.size(0)):
                img_orig_norm, img_recon_norm = images[i:i + 1], recon_dev[i:i + 1]
                ssim_map_val, ssim_score = ssim(img_orig_norm, img_recon_norm)
                data['ssim_scores'].append(1 - ssim_score.item())
                data['l2_scores'].append(F.mse_loss(img_orig_norm, img_recon_norm).item())
                data['labels'].append(labels[i].item())
                data['originals'].append(originals[i].squeeze().cpu().numpy())
                data['recons'].append(((img_recon_norm.squeeze() + 1) / 2).cpu().numpy())
                data['ssim_maps'].append((1 - ssim_map_val).squeeze().cpu().numpy())
    for key in ['labels', 'ssim_scores', 'l2_scores']: data[key] = np.array(data[key])
    return data


def visualize_alexnet_ae_results(data, num_images=4):
    """Visualization function specifically for the AlexNetAE model."""
    # Using the standardized 'calculate_optimal_threshold' function
    ssim_thresh, ssim_f1 = calculate_optimal_threshold(data['ssim_scores'], data['labels'])
    print(f"\n--- AlexNetAE Performance (based on SSIM) ---")
    print(f"Optimal Threshold: {ssim_thresh:.4f} | Best F1-Score: {ssim_f1:.4f}")

    good_indices = np.where(data['labels'] == 0)[0]
    bad_indices = np.where(data['labels'] == 1)[0]
    if len(good_indices) < num_images or len(bad_indices) < num_images:
        num_images = min(len(good_indices), len(bad_indices))

    fig, axes = plt.subplots(2, num_images, figsize=(num_images * 4, 8))
    fig.suptitle('AlexNetAE Predictions', fontsize=16)
    for i in range(num_images):
        idx_good = np.random.choice(good_indices)
        axes[0, i].imshow(data['originals'][idx_good], cmap='gray')
        axes[0, i].set_title(f"Good Sample\nSSIM Score: {data['ssim_scores'][idx_good]:.4f}")
        axes[0, i].axis('off')

        idx_bad = np.random.choice(bad_indices)
        axes[1, i].imshow(data['originals'][idx_bad], cmap='gray')
        axes[1, i].set_title(f"Defective Sample\nSSIM Score: {data['ssim_scores'][idx_bad]:.4f}")
        axes[1, i].axis('off')
    plt.tight_layout(rect=[0, 0, 1, 0.96]);
    plt.show()


def train_autoencoder(model, train_loader):
    """Training loop for the ImprovedAutoencoder model."""
    print("Training started (With Improved Autoencoder)...")
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE_AE, weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=10, gamma=0.5)
    best_loss = float('inf')
    for epoch in range(config.NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        for images, _, _, _ in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config.NUM_EPOCHS}", leave=False):
            images = images.to(config.DEVICE)
            outputs = model(images)
            loss = criterion(outputs, images)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.item() * images.size(0)
        epoch_loss = running_loss / len(train_loader.dataset)
        scheduler.step()
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.state_dict(), config.AE_MODEL_PATH)
        print(f"Epoch [{epoch + 1}/{config.NUM_EPOCHS}], Loss: {epoch_loss:.6f}, LR: {scheduler.get_last_lr()[0]:.2e}")
    print("Training completed.")


def train_vae(model, train_loader):
    """Training loop for the VariationalAutoencoder model."""
    print("Starting VAE model training...")
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE_VAE, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=config.NUM_EPOCHS)
    best_loss = float('inf')
    for epoch in range(config.NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        for images, _, _, _ in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config.NUM_EPOCHS}", leave=False):
            images = images.to(config.DEVICE)
            recon_images, mu, log_var = model(images)
            loss = vae_loss_function(recon_images, images, mu, log_var, beta=config.BETA)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        epoch_loss = running_loss / len(train_loader)
        scheduler.step()
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.state_dict(), config.VAE_MODEL_PATH)
            print(f"--> New best VAE model saved. Loss: {best_loss:.6f}")
        print(
            f"Epoch [{epoch + 1}/{config.NUM_EPOCHS}], Loss: {epoch_loss:.6f}, LR: {optimizer.param_groups[0]['lr']:.2e}")
    print("Training completed.")


def evaluate_model(model, test_loader, model_type):
    """Evaluation loop for the 'ae' and 'vae' results."""
    model.eval()
    all_labels, all_image_scores, all_original_images, all_pred_masks = [], [], [], []
    with torch.no_grad():
        for images, _, labels, original_images in tqdm(test_loader, desc="Testing"):
            images = images.to(config.DEVICE)
            if model_type == 'ae':
                recon_images = model(images)
                error_map = (images - recon_images).pow(2)
                pred_masks_batch = torch.mean(error_map, dim=1, keepdim=True)
                B, C, H, W = error_map.shape
                error_map_flat = error_map.view(B, -1)
                k1 = int(H * W * C * 0.02)
                top_k_errors, _ = torch.topk(error_map_flat, k=k1, dim=1)
                image_scores_batch = 0.5 * torch.mean(top_k_errors, dim=1) + 0.3 * torch.mean(error_map_flat,
                                                                                              dim=1) + 0.2 * torch.var(
                    error_map_flat, dim=1)
            elif model_type == 'vae':
                recon_images, _, _ = model(images)
                error_map = (images - recon_images).pow(2)
                pred_masks_batch = torch.mean(error_map, dim=1, keepdim=True)
                B, _, H, W = pred_masks_batch.shape
                error_map_flat = pred_masks_batch.view(B, -1)
                score_max = torch.amax(error_map_flat, dim=1)
                k_pixels = int(H * W * 0.01)
                top_k_errors, _ = torch.topk(error_map_flat, k=k_pixels, dim=1)
                image_scores_batch = 0.7 * score_max + 0.3 * torch.mean(top_k_errors, dim=1)
            all_labels.extend(labels.cpu().numpy())
            all_image_scores.extend(image_scores_batch.cpu().numpy())
            all_pred_masks.append(pred_masks_batch.cpu().numpy())
            all_original_images.append(original_images.cpu().numpy())
    return np.array(all_labels), np.array(all_image_scores), np.concatenate(all_original_images,
                                                                            axis=0), np.concatenate(all_pred_masks,
                                                                                                    axis=0)

def visualize_results(labels_np, scores_np, original_images_np, pred_masks_np, model_name, num_images=3):
    """Visualization function for the 'ae' and 'vae' results."""
    print(f"\n--- Visualizing {model_name} Prediction Report ---")
    optimal_threshold, best_f1 = calculate_optimal_threshold(scores_np, labels_np)
    print(f"Optimal Threshold: {optimal_threshold:.4f} (F1-Score: {best_f1:.4f})")
    predicted_labels = (scores_np > optimal_threshold).astype(int)
    accuracy = accuracy_score(labels_np, predicted_labels)
    precision = precision_score(labels_np, predicted_labels, zero_division=0)
    recall = recall_score(labels_np, predicted_labels, zero_division=0)
    image_auroc = roc_auc_score(labels_np, scores_np)
    print(f"Image AUROC: {image_auroc:.4f}")
    print(f"Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}")

    true_good_indices = np.where(labels_np == 0)[0]
    true_anomaly_indices = np.where(labels_np == 1)[0]
    if len(true_good_indices) < num_images or len(true_anomaly_indices) < num_images:
        num_images = min(len(true_good_indices), len(true_anomaly_indices))
    selected_good = np.random.choice(true_good_indices, num_images, replace=False)
    selected_anomalies = np.random.choice(true_anomaly_indices, num_images, replace=False)

    fig, axes = plt.subplots(4, num_images, figsize=(num_images * 4, 14))
    plt.suptitle(f"{model_name} Predictions", fontsize=16, y=1.02)
    for i in range(num_images):
        idx_good = selected_good[i]
        axes[0, i].imshow(original_images_np[idx_good].transpose(1, 2, 0))
        axes[0, i].set_title(
            f"True: Good\nPred: {'Good' if predicted_labels[idx_good] == 0 else 'Defect'}\nScore: {scores_np[idx_good]:.4f}")
        axes[0, i].axis('off')

        idx_bad = selected_anomalies[i]
        axes[1, i].imshow(original_images_np[idx_bad].transpose(1, 2, 0))
        axes[1, i].set_title(
            f"True: Defect\nPred: {'Defect' if predicted_labels[idx_bad] == 1 else 'Good'}\nScore: {scores_np[idx_bad]:.4f}")
        axes[1, i].axis('off')

        axes[2, i].imshow(pred_masks_np[idx_bad].squeeze(), cmap='jet')
        axes[2, i].set_title("Anomaly Map (Defect)")
        axes[2, i].axis('off')

        heatmap_norm = cv2.normalize(pred_masks_np[idx_bad].squeeze(), None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        _, thresh_map = cv2.threshold(heatmap_norm, 40, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        img_to_draw_on = cv2.cvtColor((original_images_np[idx_bad].transpose(1, 2, 0) * 255).astype(np.uint8),
                                      cv2.COLOR_RGB2BGR)
        if contours:
            cv2.drawContours(img_to_draw_on, contours, -1, (0, 0, 255), 2)
        axes[3, i].imshow(cv2.cvtColor(img_to_draw_on, cv2.COLOR_BGR2RGB))
        axes[3, i].set_title("Segmentation (Defect)")
        axes[3, i].axis('off')

    plt.tight_layout(pad=1.0)
    plt.show()


def main(model_type, force_train=False):
    if not os.path.isdir(config.DATA_DIR):
        raise FileNotFoundError(f"Dataset directory not found: {config.DATA_DIR}")
    print(f"Using device: {config.DEVICE}")

    # --- AlexNetAE Model Pipeline ---
    if model_type == 'alexnet_ae':
        print(f"\n[[[ Running pipeline for {model_type} ]]]")
        dataset = MVTecDataset(root_dir=config.DATA_DIR, phase='train', model_type=model_type)
        train_loader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True)

        model = AlexNetAE().to(config.DEVICE)
        if not os.path.exists(config.ALEXNET_MODEL_PATH) or force_train:
            train_alexnet_ae(model, train_loader)

        print(f"Loading best model for {model_type}...")
        model.load_state_dict(torch.load(config.ALEXNET_MODEL_PATH, map_location=config.DEVICE))

        test_dataset = MVTecDataset(root_dir=config.DATA_DIR, phase='test', model_type=model_type)
        test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False)

        eval_data = evaluate_alexnet_ae(model, test_loader)
        visualize_alexnet_ae_results(eval_data)
        return

    # --- Pipeline for other results ('ae', 'vae') ---
    print(f"\n[[[ Running pipeline for {model_type} ]]]")
    train_dataset = MVTecDataset(root_dir=config.DATA_DIR, phase='train', model_type=model_type)
    test_dataset = MVTecDataset(root_dir=config.DATA_DIR, phase='test', model_type=model_type)
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=2)

    model_name = ""
    if model_type == 'ae':
        model = ImprovedAutoencoder(dropout_rate=0.3).to(config.DEVICE)
        model_name = "Improved Autoencoder"
        if not os.path.exists(config.AE_MODEL_PATH) or force_train:
            train_autoencoder(model, train_loader)
        model.load_state_dict(torch.load(config.AE_MODEL_PATH))

    elif model_type == 'vae':
        model = VariationalAutoencoder(latent_dim=config.LATENT_DIM).to(config.DEVICE)
        model_name = "Variational Autoencoder"
        if not os.path.exists(config.VAE_MODEL_PATH) or force_train:
            train_vae(model, train_loader)
        model.load_state_dict(torch.load(config.VAE_MODEL_PATH))

    else:
        raise ValueError("Invalid model type specified.")

    print(f"\nBest model loaded: {model_name}")
    labels_np, scores_np, original_images_np, pred_masks_np = evaluate_model(model, test_loader, model_type)
    visualize_results(labels_np, scores_np, original_images_np, pred_masks_np, model_name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train and evaluate anomaly detection results.")
    parser.add_argument('--model', type=str, required=True, choices=['ae', 'vae', 'alexnet_ae'],
                        help="Type of model to train: 'ae', 'vae', or 'alexnet_ae'.")
    parser.add_argument('--force-train', action='store_true', help="Force retraining of the model.")
    args = parser.parse_args()
    main(args.model, args.force_train)