import torch
import torch.nn as nn
import torch.nn.functional as F

class VariationalAutoencoder(nn.Module):
    def __init__(self, latent_dim=128):
        super(VariationalAutoencoder, self).__init__()
        self.latent_dim = latent_dim

        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
        )

        self.fc_mu = nn.Conv2d(256, latent_dim, kernel_size=16)
        self.fc_log_var = nn.Conv2d(256, latent_dim, kernel_size=16) ## since there is logarithm, variance will be non-negative.
        self.decoder_entry = nn.ConvTranspose2d(latent_dim, 256, kernel_size=16)

        # Decoder
        self.decoder = nn.Sequential(
            nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Tanh()
        )

    # Random sampling is not differentiable so problem with backpropagation (chain rule).
    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)  ## Random epsilon value
        return mu + eps * std ## Now, randomness comes from eps, not mu and std so now it is differentiable.

    def forward(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        log_var = self.fc_log_var(h)
        z = self.reparameterize(mu, log_var)
        recon_x = self.decoder(self.decoder_entry(z))
        return recon_x, mu, log_var

def vae_loss_function(recon_x, x, mu, log_var, beta=1.0):
    recon_loss = F.mse_loss(recon_x, x, reduction='sum') / x.shape[0]
    kld_loss = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
    return recon_loss + beta * kld_loss