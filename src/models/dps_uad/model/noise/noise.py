import torch
import math

import torch
import math

def sample_ring_spectral_noise(
    x_0,
    time,
    sigma2=1.0,
    r_LF=0.2,
    r_HF=0.15,
    width=0.04,
    alpha=0.5,
    eps=1e-12,
):
    """
    Generate Gaussian ring-shaped spectral noise, matching the NumPy implementation.
    
    Args:
        x_0: (B, C, H, W) tensor, only used for shape/device
        time: scalar or (B,) tensor in [0,1]
        sigma2: target spectral variance (after normalization)
        r_HF, r_LF: starting and ending radii (normalized frequency)
        width: Gaussian ring width
        alpha: exponential decay rate for the radius trajectory
        eps: numerical stability
    Returns:
        noise: spatial noise (B, C, H, W)
        lam: spectral variance Λ_t(ω)
    """

    B, C, H, W = x_0.shape
    device = x_0.device

    # ----------------------------
    # 1. Frequency grid (normalized rho)
    # ----------------------------
    fy, fx = torch.meshgrid(
        torch.fft.fftfreq(H, d=1.0),
        torch.fft.fftfreq(W, d=1.0),
        indexing="ij"
    )
    fy = fy.to(device)
    fx = fx.to(device)
    rho = torch.sqrt(fx**2 + fy**2)        # [H,W]
    rho_norm = rho / rho.max()             # normalize to [0,1]

    rho_norm = rho_norm.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]

    # ----------------------------
    # 2. Time → ring radius
    # ----------------------------
    # time ∈ [0,1]
    t = time.view(-1, 1, 1, 1).to(device)

    # Tau = 1 - exp(-α * t)
    tau = 1 - torch.exp(-alpha * t)

    # Interpolate ring radius
    r0 = r_LF * (1 - tau) + r_HF * tau     # [B,1,1,1]

    # Broadcast to match rho
    r0 = r0.expand(B, C, H, W)

    # ----------------------------
    # 3. Gaussian ring spectrum Λ_t(ω)
    # ----------------------------
    lam = torch.exp(-((rho_norm - r0)**2) / (2 * width**2))

    # Normalize mean energy → sigma2
    lam = lam / lam.mean(dim=(-2, -1), keepdim=True) * sigma2

    # ----------------------------
    # 4. Complex Gaussian noise in Fourier domain
    # ----------------------------
    eps_real = torch.randn(B, C, H, W, device=device)
    eps_imag = torch.randn(B, C, H, W, device=device)
    eps_complex = eps_real + 1j * eps_imag

    spectral_noise = torch.sqrt(torch.clamp(lam / 2, min=eps)) * eps_complex

    # ----------------------------
    # 5. Inverse FFT → spatial noise
    # ----------------------------
    noise = torch.fft.ifft2(spectral_noise, norm="ortho").real

    return noise, lam


def sample_spectral_noise_Qk(
    x_0,
    time,
    sigma_min=1e-4,
    sigma_max=1.,
    alpha_min=0.6,
    alpha_max=10.0,
    gamma=.7,
    eta_alpha=1.2,
    eps=1e-6,
):
    """
    Sample noise ε_t ~ N(0, Q_t) where Q_t = F⁻¹ Λ_t F,
    and Λ_t(ω) = σ_t² (1 + ||ω||²)^(-α_t).

    Args:
        x_0: Tensor of shape (B, C, H, W)
        time: Scalar or tensor in [0, 1]
        sigma_min, sigma_max: variance bounds
        alpha_min, alpha_max: spectral slope bounds
        gamma, eta_alpha: schedule exponents
    Returns:
        noise: Real-valued spatial noise sampled from N(0, Q_t)
        lam: Spectral variance Λ_t(ω)
    """

    B, C, H, W = x_0.shape
    device = x_0.device
    t = time.view(-1, 1, 1, 1).to(device)  # broadcastable

    # --- 1. Frequency grid ---
    fy, fx = torch.meshgrid(
        torch.fft.fftfreq(H, d=1.0),
        torch.fft.fftfreq(W, d=1.0),
        indexing="ij",
    )
    fy, fx = fy.to(device) * 2 * torch.pi, fx.to(device) * 2 * torch.pi
    omega = torch.sqrt(fx**2 + fy**2).unsqueeze(0).unsqueeze(0)

    # --- 2. Time-dependent parameters ---
    sigma_t = sigma_min + (sigma_max - sigma_min) * (1 - t) ** gamma
    alpha_t = alpha_min + (alpha_max - alpha_min) * (1 - t) ** eta_alpha

    # --- 3. Spectral covariance Λ_t(ω) ---
    lam = (sigma_t**2) * (1 + (omega**2)) ** (-alpha_t)
    lam = lam / lam.mean(dim=(-2, -1), keepdim=True) * (sigma_t**2)
    # --- 4. Generate complex Gaussian noise in Fourier domain ---
    eps_real = torch.randn(B, C, H, W, device=device)
    eps_imag = torch.randn(B, C, H, W, device=device)
    eps_complex = eps_real + 1j * eps_imag

    # Apply frequency weighting (√Λ_t)
    spectral_noise = torch.sqrt(torch.clamp(lam / 2, min=eps)) * eps_complex

    # --- 5. Transform back to spatial domain (real-valued) ---
    noise = torch.fft.ifft2(spectral_noise, norm="ortho", dim = (-2,-1)).real

    return noise, lam

def blob_noise(x_0, blob_scale=0.05, bandwidth=0.02):
    """
    Generate real-valued blobby noise in the shape of x_0 using structured Fourier sampling.

    Parameters:
        x_0 (Tensor): Input tensor of shape (B, C, H, W) to infer shape and device.
        blob_scale (float or tuple): Float or (min, max) to sample log-uniformly.
        bandwidth (float): Frequency spread of Gaussian band-pass.

    Returns:
        noise (Tensor): Real-valued noise tensor of shape (B, C, H, W).
    """
    B, C, H, W = x_0.shape
    device = x_0.device

    # 2D frequency grid
    yy, xx = torch.meshgrid(
        torch.fft.fftfreq(H, d=1.0), torch.fft.fftfreq(W, d=1.0), indexing='ij'
    )
    freq_mag = torch.sqrt(xx**2 + yy**2).to(device)

    # Gaussian band-pass mask
    mask = torch.exp(-((freq_mag - blob_scale) ** 2) / (2 * bandwidth ** 2)) + 1e-2
    mask = mask.view(1, 1, H, W)  # reshape for broadcasting

    energy = mask.pow(2).sum(dim=(-2, -1), keepdim=True)
    target_energy = H * W

    mask = torch.sqrt(target_energy/energy) * mask


    # Random complex noise
    xi_real = torch.randn(B, C, H, W, device=device)
    xi_imag = torch.randn(B, C, H, W, device=device)
    xi = (xi_real + 1j * xi_imag)

    spectrum = mask * xi

    # Inverse FFT (no need for ifftshift)
    noise = torch.fft.ifft2(spectrum, norm = "ortho").real

    return noise

def fourier_noise_rad1(x_0, k=1.0):
    B, C, H, W = x_0.shape
    device = x_0.device

    # Frequency grid
    yy, xx = torch.meshgrid(
        torch.fft.fftfreq(H, d=1.0), torch.fft.fftfreq(W, d=1.0), indexing='ij'
    )
    radius = torch.sqrt(xx**2 + yy**2).to(device)  # shape (H, W)
    radius = radius / radius.max()
    # Build amplitude shaping
    amplitude = torch.clamp(radius, min=1e-3).pow(k)
    energy = amplitude.pow(2).sum(dim=(-2, -1), keepdim=True)
    target_energy = H * W
    amplitude = amplitude / torch.sqrt(energy / target_energy)  # Normalize energy

    # Generate complex white noise (CN(0, 2))
    xi_real = torch.randn(B, C, H, W, device=device)
    xi_imag = torch.randn(B, C, H, W, device=device)
    xi = (xi_real + 1j * xi_imag)

    # Build the spectrum and transform
    spectrum = amplitude.to(xi.dtype) * xi

    noise = torch.fft.ifft2(torch.fft.ifftshift(spectrum,dim=(-2, -1)) , norm='ortho').real

    return noise


def fourier_noise_rad(x_0, k=1.0):
    B, C, H, W = x_0.shape
    device = x_0.device

    # Frequency grid
    yy, xx = torch.meshgrid(
        torch.fft.fftfreq(H, d=1.0), torch.fft.fftfreq(W, d=1.0), indexing='ij'
    )
    radius = torch.sqrt(xx**2 + yy**2).to(device)  # shape (H, W)
    # Build amplitude shaping
    amplitude = torch.clamp(radius, min=1e-3) ** (-k)
    
    # Set DC component to zero (enforce mean zero)

    # Generate complex white noise (CN(0, 2))
    xi_real = torch.randn(B, C, H, W, device=device)
    xi_imag = torch.randn(B, C, H, W, device=device)
    xi = (xi_real + 1j * xi_imag) / math.sqrt(2)

    def make_hermitian_symmetric(xi):
        B, C, H, W = xi.shape
        xi_sym = torch.zeros_like(xi, dtype=torch.complex64)

        h_half = H // 2 + 1
        w_half = W // 2 + 1

        # Copy top-left (direct)
        xi_sym[..., :h_half, :w_half] = xi[..., :h_half, :w_half]

        # Mirror bottom-left (along vertical axis)
        bottom_rows = H - h_half
        if bottom_rows > 0:
            xi_sym[..., -bottom_rows:, :w_half] = xi[..., 1:h_half-1, :w_half].flip(-2).conj()

        # Mirror top-right (along horizontal axis)
        right_cols = W - w_half
        if right_cols > 0:
            xi_sym[..., :h_half, -right_cols:] = xi[..., :h_half, 1:w_half-1].flip(-1).conj()

        # Mirror bottom-right (along both axes)
        if bottom_rows > 0 and right_cols > 0:
            xi_sym[..., -bottom_rows:, -right_cols:] = xi[..., 1:h_half-1, 1:w_half-1].flip(-2, -1).conj()

        # Enforce real-valued DC and Nyquist frequencies
        xi_sym[..., 0, 0] = xi_sym[..., 0, 0].real.clone()
        if H % 2 == 0:
            xi_sym[..., H//2, 0] = xi_sym[..., H//2, 0].real.clone()
        if W % 2 == 0:
            xi_sym[..., 0, W//2] = xi_sym[..., 0, W//2].real.clone()
        if H % 2 == 0 and W % 2 == 0:
            xi_sym[..., H//2, W//2] = xi_sym[..., H//2, W//2].real.clone()

        return xi_sym



    xi = make_hermitian_symmetric(xi.clone())

    # Build the spectrum and transform
    spectrum = amplitude.to(xi.dtype) * xi

    energy = (spectrum.real ** 2 + spectrum.imag ** 2).sum(dim=(-2, -1), keepdim=True)
    target_energy = H * W
    spectrum = spectrum / torch.sqrt(energy / target_energy)
    noise = torch.fft.ifft2(spectrum, norm='ortho').real

    return noise


def fourier_noise_data(x_0, k = 1.):
    B, C, H, W = x_0.shape

    ftimg = torch.fft.rfft2(x_0, norm = "ortho")

    amplitude = torch.abs(ftimg)
    amplitude[..., 0,0] = 0.0

    positive_mask = amplitude > 0
    amplitude = amplitude.clone()  # Avoid in-place op if needed
    amplitude[positive_mask] = (amplitude ** k)[positive_mask]

    energy = amplitude.pow(2).sum(dim=(-2, -1), keepdim=True)
    target_energy = H*W

    
    xi = torch.randn_like(ftimg)

    spectrum = torch.sqrt(target_energy/(2*energy)) * amplitude * xi 

    return torch.fft.irfft2(spectrum, norm = "ortho")



def fourier_noise_data_unorm(x_0, k = 1.):
    B, C, H, W = x_0.shape

    ftimg = torch.fft.rfft2(x_0, norm = "ortho")

    amplitude = torch.abs(ftimg)
    amplitude[..., 0,0] = 0.0

    enregy_image = amplitude.pow(2).sum(dim=(-2, -1), keepdim=True)


    positive_mask = amplitude > 0
    amplitude = amplitude.clone()  # Avoid in-place op if needed
    amplitude[positive_mask] = (amplitude ** k)[positive_mask]
    
    energy_amp = amplitude.pow(2).sum(dim=(-2, -1), keepdim=True)
    
    xi = torch.randn_like(ftimg)
    norm = torch.sqrt(enregy_image/energy_amp)
    spectrum = norm * amplitude * xi 

    return torch.fft.irfft2(spectrum, norm = "ortho")


def blob_noise_time(
    x_0,
    time,
    blob_scale=0.05,
    bandwidth=0.02,
    low_min=0.02,
    high_max=0.3,
    eps=1e-2,
):
    B, C, H, W = x_0.shape
    device = x_0.device

    # time-dependent high-frequency cutoff
    high = low_min + (high_max - low_min) * time
    high = high.view(-1, 1, 1, 1).to(device)

    # frequency grid
    yy, xx = torch.meshgrid(
        torch.fft.fftfreq(H, d=1.0),
        torch.fft.fftfreq(W, d=1.0),
        indexing="ij",
    )
    yy, xx = yy.to(device), xx.to(device)

    freq_mag = torch.sqrt(xx**2 + yy**2).unsqueeze(0).unsqueeze(0)
    mask = torch.exp(-((freq_mag - 0.02) ** 2) / (2 * high**2)) + eps

    # normalize energy
    energy = mask.pow(2).sum(dim=(-2, -1), keepdim=True)
    target_energy = H * W
    mask = torch.sqrt(target_energy / energy) * mask

    # generate complex Gaussian noise in Fourier domain
    xi_real = torch.randn(B, C, H, W, device=device)
    xi_imag = torch.randn(B, C, H, W, device=device)
    xi = xi_real + 1j * xi_imag

    spectrum = mask * xi
    noise = torch.fft.ifft2(spectrum, norm="ortho").real
    return noise
