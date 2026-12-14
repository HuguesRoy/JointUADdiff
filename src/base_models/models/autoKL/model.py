import torch
import torch.nn as nn
import torch.nn.functional as F
import lpips
import numpy as np
from base_models import BaseModel, AdversarialBaseModel

# adapted from https://github.com/CompVis/latent-diffusion/blob/main/ldm
class DiagonalGaussianDistribution(object):
    def __init__(self, parameters, deterministic=False):
        self.parameters = parameters
        self.mean, self.logvar = torch.chunk(parameters, 2, dim=1)
        self.logvar = torch.clamp(self.logvar, -30.0, 20.0)
        self.deterministic = deterministic
        self.std = torch.exp(0.5 * self.logvar)
        self.var = torch.exp(self.logvar)
        if self.deterministic:
            self.var = self.std = torch.zeros_like(self.mean)

    def sample(self):
        x = self.mean + self.std * torch.randn_like(self.mean)
        return x

    def kl(self, other=None):
        if self.deterministic:
            return self.mean.new_zeros(1)
        else:
            if other is None:
                return 0.5 * torch.sum(torch.pow(self.mean, 2)
                                       + self.var - 1.0 - self.logvar,
                                       dim=[1, 2, 3])
            else:
                return 0.5 * torch.sum(
                    torch.pow(self.mean - other.mean, 2) / other.var
                    + self.var / other.var - 1.0 - self.logvar + other.logvar,
                    dim=[1, 2, 3])

    def nll(self, sample, dims=[1,2,3]):
        if self.deterministic:
            return self.mean.new_zeros(1)
        logtwopi = np.log(2.0 * np.pi)
        return 0.5 * torch.sum(
            logtwopi + self.logvar + torch.pow(sample - self.mean, 2) / self.var,
            dim=dims)

    def mode(self):
        return self.mean


class AutoencoderKL(BaseModel):
    def __init__(
        self,
        encoder,
        decoder,
        model_config,
    ):
        super().__init__()

        self._init_config(model_config)

        self.encoder = encoder
        self.decoder = decoder

        self.quant_conv = nn.Conv2d(
            2 * self.encoder.z_channels,
            2 * self.embed_dim,
            kernel_size=1,
        )

        self.post_quant_conv = nn.Conv2d(
            self.embed_dim,
            self.encoder.z_channels,
            kernel_size=1,
        )

        if self.perceptual_weight > 0.0 and self.use_perceptual_loss:
            self.lpips_mode()
        else:
            self.perceptual_loss = None

        self.logvar = nn.Parameter(torch.ones(size=()) * self.logvar_init)

    def _init_config(self, model_config):
        self.embed_dim = model_config.embed_dim
        # loss config
        self.logvar_init = model_config.logvar_init
        self.pixelloss_weight = model_config.pixelloss_weight
        self.kl_weight = model_config.kl_weight
        self.perceptual_weight = model_config.perceptual_weight
        self.use_perceptual_loss = model_config.use_perceptual_loss


    def lpips_mode(self):
        self.perceptual_loss = lpips.LPIPS(
            pretrained=True,
            pnet_rand=False,
            net="squeeze",
            eval_mode=True,
            spatial=True,
            lpips=True,
        )

        self.perceptual_loss.eval()

        for p in self.perceptual_loss.parameters():
            p.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        # LPIPS is a frozen metric; parent train() must not enable its dropout.
        if self.perceptual_loss is not None:
            self.perceptual_loss.eval()
        return self

    def encode(self, x):
        h = self.encoder(x)
        moments = self.quant_conv(h)
        posterior = DiagonalGaussianDistribution(moments)
        return posterior

    def decode(self, z):
        z = self.post_quant_conv(z)
        return self.decoder(z)

    def get_last_layer(self):
        return self.decoder.conv_out.weight

    def forward(self, x, sample_posterior=True):
        posterior = self.encode(x)

        if sample_posterior:
            z = posterior.sample()
        else:
            z = posterior.mode()

        reconstruction = self.decode(z)
        return reconstruction, posterior

    def reconstruction_loss(self, image, reconstruction):
        # Elementwise operations support strided tensors without layout copies.
        rec_loss = torch.abs(image - reconstruction)

        rec_loss = self.pixelloss_weight * rec_loss

        if self.perceptual_loss is not None and self.perceptual_weight > 0.0:
            p_loss = self.perceptual_loss(
                image.contiguous(),
                reconstruction.contiguous(),
            )
            rec_loss = rec_loss + self.perceptual_weight * p_loss

        return rec_loss

    def loss_kl_nll(self, image, reconstruction, posterior):
        rec_loss = self.reconstruction_loss(image, reconstruction)

        nll_loss = rec_loss / torch.exp(self.logvar) + self.logvar

        weighted_nll_loss = torch.sum(nll_loss) / nll_loss.shape[0]

        kl_loss = posterior.kl()
        kl_loss = torch.sum(kl_loss) / kl_loss.shape[0]

        loss = weighted_nll_loss + self.kl_weight * kl_loss

        return loss

    def train_step(self, dict_ord):
        image = dict_ord["image"]

        reconstruction, posterior = self(image)

        loss = self.loss_kl_nll(
            image=image,
            reconstruction=reconstruction,
            posterior=posterior,
        )

        return loss 


class AutoencoderKLGAN(AdversarialBaseModel):
    def __init__(
        self,
        model: AutoencoderKL,
        discriminator,
        save_discriminator,
        model_config,
    ):
        super().__init__(discriminator, save_discriminator)

        self.model = model

        self._init_config(model_config)

    def _init_config(self, model_config):
        self.model_config = model_config

        self.disc_factor = model_config.disc_factor
        self.disc_weight = model_config.disc_weight

        self.disc_loss = model_config.disc_loss

    def disc_loss_fn(self, logits_real, logits_fake):

        if self.disc_loss == "vanilla":
            d_loss = 0.5 * (
                torch.mean(torch.nn.functional.softplus(-logits_real)) +
                torch.mean(torch.nn.functional.softplus(logits_fake)))
            return d_loss
        elif self.disc_loss == "hinge":
            loss_real = torch.mean(F.relu(1. - logits_real))
            loss_fake = torch.mean(F.relu(1. + logits_fake))
            d_loss = 0.5 * (loss_real + loss_fake)
            return d_loss


    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer):
        nll_grads = torch.autograd.grad(
            nll_loss,
            last_layer,
            retain_graph=True,
            create_graph=False,
        )[0]

        g_grads = torch.autograd.grad(
            g_loss,
            last_layer,
            retain_graph=True,
            create_graph=False,
        )[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.disc_weight

        return d_weight

    def train_step_generator(
        self,
        dict_ord,
        use_discriminator=True,
    ):
        image = dict_ord["image"]

        reconstruction, posterior = self.model(image)

        ae_loss = self.model.loss_kl_nll(
            image=image,
            reconstruction=reconstruction,
            posterior=posterior,
        )

        if not use_discriminator or self.disc_factor <= 0.0 or self.disc_weight == 0.0:
            return ae_loss

        logits_fake = self.discriminator(reconstruction.contiguous())
        g_loss = -torch.mean(logits_fake)


        d_weight = self.calculate_adaptive_weight(
            ae_loss,
            g_loss,
            last_layer=self.model.get_last_layer(),
        )

        loss = ae_loss + d_weight * self.disc_factor * g_loss

        return loss

    def train_step_discriminator(self, dict_ord):
        image = dict_ord["image"]

        with torch.no_grad():
            reconstruction, _ = self.model(image)

        logits_real = self.discriminator(image.contiguous())
        logits_fake = self.discriminator(reconstruction.contiguous())

        d_loss = self.disc_factor * self.disc_loss_fn(
            logits_real=logits_real,
            logits_fake=logits_fake,
        )

        return d_loss
    
    @torch.no_grad()
    def sample_train(self, n_samples: int, batch) -> torch.Tensor:
        """
        """
        self.eval()  # ensure dropout/batchnorm use eval mode

        images = batch["image"].to(next(self.parameters()).device)  # move to same device as model

        n = int(n_samples**0.5)
        if n * n != n_samples:
            raise ValueError("n_samples must be a perfect square for visualization.")

        if images.size(0) < n_samples:
            raise ValueError("Not enough images in batch to sample from.")

        # Take first n_samples
        images_sub = images[:n_samples]

        rec, _  = self.model(images_sub)

        # Concatenate [original, reconstruction] pairs
        out = torch.cat([images_sub, rec], dim=0)

        self.train()  # restore training mode afterwards
        return out

    
        
