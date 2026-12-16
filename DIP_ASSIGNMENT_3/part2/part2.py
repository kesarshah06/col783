


#..................................................part: 2........................................................

import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy.fftpack import dct, idct
import pywt
import os

image_path = "headphones.webp"                                                                                   #loading the image
output_dir = "output_images"
os.makedirs(output_dir, exist_ok=True)
img_bgr = cv2.imread(image_path)
if img_bgr is None:
    img_gray = np.random.randint(0, 256, (512, 512), dtype=np.uint8)                                             # fallback dummy image
else:
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)                                                         # converting the image to grayscale                                                                           

max_dim = 512                                                                                                    # resizing the image to 512*512
h, w = img_gray.shape
scale = min(1.0, max_dim / max(h, w))
new_w = int(w * scale)
new_h = int(h * scale)
img_resized = cv2.resize(img_gray, (new_w, new_h), interpolation=cv2.INTER_AREA)

crop_h = (img_resized.shape[0] // 16) * 16
crop_w = (img_resized.shape[1] // 16) * 16
img = img_resized[:crop_h, :crop_w].astype(np.float64)                                                           # using float64 for precision

print(f"Image dimensions: {img.shape[0]} x {img.shape[1]}")


#..................................................2.1: Transforms and Visualization.............................

def dct2(a):
    return dct(dct(a.T, norm='ortho').T, norm='ortho')                                                           # 2D DCT using scipy

def idct2(a):
    return idct(idct(a.T, norm='ortho').T, norm='ortho')                                                         # 2D Inverse DCT

def block_dct2(a, block_size=16):
    h, w = a.shape
    out = np.zeros_like(a)
    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            out[i:i+block_size, j:j+block_size] = dct2(a[i:i+block_size, j:j+block_size])                        # applying DCT on 16x16 blocks
    return out

def block_idct2(a, block_size=16):
    h, w = a.shape
    out = np.zeros_like(a)
    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            out[i:i+block_size, j:j+block_size] = idct2(a[i:i+block_size, j:j+block_size])                       # applying inverse DCT on 16x16 blocks
    return out

def haar2(a, levels=4):
    coeffs = pywt.wavedec2(a, 'haar', level=levels)                                                              # multi-level Haar transform
    arr, slices = pywt.coeffs_to_array(coeffs)                                                                   # flattening to 2D array
    return arr, slices

def ihaar2(arr, slices):
    coeffs = pywt.array_to_coeffs(arr, slices, output_format='wavedec2')                                         # unflattening coefficients
    return pywt.waverec2(coeffs, 'haar')                                                                         # inverse Haar transform

img_dct = dct2(img)
img_block_dct = block_dct2(img)
img_haar, haar_slices = haar2(img, levels=4)

rec_dct = idct2(img_dct)
rec_block_dct = block_idct2(img_block_dct)
rec_haar = ihaar2(img_haar, haar_slices)

#..................................................verifying reconstructions......................................

print(f"Max reconstruction error DCT: {np.max(np.abs(img - rec_dct)):.4f}")
print(f"Max reconstruction error Block DCT: {np.max(np.abs(img - rec_block_dct)):.4f}")
print(f"Max reconstruction error Haar: {np.max(np.abs(img - rec_haar)):.4f}")

def vis_coeffs(c):
    return np.log(1 + np.abs(c))                                                                                 # handling negative coeffs via absolute value and log scale for visualization

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes[0, 0].imshow(img, cmap='gray'); axes[0, 0].set_title("Original Image")
axes[0, 1].imshow(vis_coeffs(img_dct), cmap='gray'); axes[0, 1].set_title("Full DCT")
axes[0, 2].imshow(vis_coeffs(img_block_dct), cmap='gray'); axes[0, 2].set_title("16x16 Block DCT")
axes[1, 0].imshow(vis_coeffs(img_haar), cmap='gray'); axes[1, 0].set_title("Haar (4 levels)")

axes[1, 1].hist(img.ravel(), bins=50, alpha=0.5, label='Original')
axes[1, 1].set_title("Image Histogram")
axes[1, 2].hist(img_dct.ravel(), bins=50, alpha=0.3, label='DCT', range=(-50, 50))
axes[1, 2].hist(img_haar.ravel(), bins=50, alpha=0.3, label='Haar', range=(-50, 50))
axes[1, 2].legend(); axes[1, 2].set_title("Coefficient Histograms (Cropped)")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "transform_visualizations.png"))
plt.close(fig)

#..................................................2.2: Retaining Top 1/16th Coefficients.........................

def truncate_coeffs(coeffs, fraction=1/16):
    threshold = np.percentile(np.abs(coeffs), 100 * (1 - fraction))                                              # finding threshold to keep top fraction
    mask = np.abs(coeffs) >= threshold
    truncated = coeffs * mask
    deleted = coeffs * (~mask)
    return truncated, deleted

dct_trunc, dct_del = truncate_coeffs(img_dct)
block_dct_trunc, block_dct_del = truncate_coeffs(img_block_dct)
haar_trunc, haar_del = truncate_coeffs(img_haar)

rec_dct_trunc = idct2(dct_trunc)
rec_block_dct_trunc = block_idct2(block_dct_trunc)
rec_haar_trunc = ihaar2(haar_trunc, haar_slices)

def calc_mse(original, reconstructed):
    return np.mean((original - reconstructed) ** 2)

mse_dct_actual = calc_mse(img, rec_dct_trunc)
mse_dct_theory = np.sum(dct_del ** 2) / img.size                                                                 # theoretical MSE from sum of squared deleted coeffs

print(f"\nTop 1/16th Retention Results:")
print(f"Full DCT MSE: Actual = {mse_dct_actual:.4f}, Theoretical = {mse_dct_theory:.4f}")

mse_haar_actual = calc_mse(img, rec_haar_trunc)
mse_haar_theory = np.sum(haar_del ** 2) / img.size
print(f"Haar MSE: Actual = {mse_haar_actual:.4f}, Theoretical = {mse_haar_theory:.4f}")

#..................................................2.3: Denoising (PSNR = 20 dB).................................

noise_variance = (255**2) / (10**(20/10))                                                                        # PSNR = 10 * log10(255^2 / MSE) => MSE = 255^2 / 10^(PSNR/10)
noise = np.random.normal(0, np.sqrt(noise_variance), img.shape)
img_noisy = img + noise                                                                                          # adding gaussian noise

def hard_thresh(c, t):
    return c * (np.abs(c) >= t)                                                                                  # zeroes out coefficients below threshold

def soft_thresh(c, t):
    return np.sign(c) * np.maximum(np.abs(c) - t, 0)                                                             # shrinks coefficients towards zero

def search_best_threshold(noisy_coeffs, original_img, inv_transform_func, thresh_func):
    max_val = np.max(np.abs(noisy_coeffs))
    thresholds = np.linspace(0, max_val * 0.2, 20)                                                               # testing 20 candidate thresholds
    best_mse = float('inf')
    best_t = 0
    best_img = None
    
    for t in thresholds:
        denoised_coeffs = thresh_func(noisy_coeffs, t)
        rec = inv_transform_func(denoised_coeffs)
        mse = calc_mse(original_img, rec)
        if mse < best_mse:
            best_mse = mse
            best_t = t
            best_img = rec
            
    return best_img, best_mse, best_t

noisy_dct = dct2(img_noisy)
noisy_haar, _ = haar2(img_noisy, levels=4)

#..................................................optimizing DCT denoising......................................

dct_hard_img, dct_hard_mse, _ = search_best_threshold(noisy_dct, img, idct2, hard_thresh)
dct_soft_img, dct_soft_mse, _ = search_best_threshold(noisy_dct, img, idct2, soft_thresh)

#..................................................optimizing Haar denoising.....................................

inv_haar = lambda c: ihaar2(c, haar_slices)
haar_hard_img, haar_hard_mse, _ = search_best_threshold(noisy_haar, img, inv_haar, hard_thresh)
haar_soft_img, haar_soft_mse, _ = search_best_threshold(noisy_haar, img, inv_haar, soft_thresh)

print(f"\nDenoising MSE Results (PSNR=20dB Noise):")
print(f"DCT Hard Thresholding MSE: {dct_hard_mse:.2f}")
print(f"DCT Soft Thresholding MSE: {dct_soft_mse:.2f}")
print(f"Haar Hard Thresholding MSE: {haar_hard_mse:.2f}")
print(f"Haar Soft Thresholding MSE: {haar_soft_mse:.2f}")

#..................................................saving output images..........................................

def save_image(image, filename):
    image_uint8 = np.clip(image, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(output_dir, filename), image_uint8)

save_image(img, "original.png")
save_image(rec_dct, "reconstructed_dct.png")
save_image(rec_block_dct, "reconstructed_block_dct.png")
save_image(rec_haar, "reconstructed_haar.png")
save_image(rec_dct_trunc, "reconstructed_truncated_dct.png")
save_image(rec_block_dct_trunc, "reconstructed_truncated_block_dct.png")
save_image(rec_haar_trunc, "reconstructed_truncated_haar.png")
save_image(img_noisy, "noisy.png")
save_image(dct_hard_img, "denoised_dct_hard.png")
save_image(dct_soft_img, "denoised_dct_soft.png")
save_image(haar_hard_img, "denoised_haar_hard.png")
save_image(haar_soft_img, "denoised_haar_soft.png")