

#..................................................part: 1........................................................

import numpy as np
import matplotlib.pyplot as plt
from skimage import io, color, filters, morphology
from skimage.morphology import disk
import os

#..................................................Setup and Image Loading........................................

image_path = '/Users/preksharathal/Documents/DIP_ASSIGNMENT_3/part1/waterbody.jpg'
output_dir = '/Users/preksharathal/Documents/DIP_ASSIGNMENT_3/part1/output_images'
os.makedirs(output_dir, exist_ok=True)

img_rgb = io.imread(image_path)                                                                                  #loading the image
img_gray = color.rgb2gray(img_rgb)                                                                               #converting the image to grayscale

#..................................1.1: Separating Rivers and Lakes using Closing..................................

separation_radius = 15                                                                                           # disk larger than river width, smaller than lakes

closed_img = morphology.closing(img_gray, disk(separation_radius))                                               # grayscale closing fills narrow dark regions (rivers)

#..................................1.2: Extract Rivers (Black Top-Hat Transform)...................................

rivers_gray = closed_img - img_gray                                                                              # difference highlights what was filled

thresh_rivers = filters.threshold_otsu(rivers_gray[rivers_gray > 0.01])                                          # threshold to get binary river mask
rivers_binary = rivers_gray > thresh_rivers

rivers_binary = morphology.opening(rivers_binary, disk(1))                                                       # minor cleanup of river mask

#..................................1.3: Extract Lakes..............................................................

thresh_lakes = filters.threshold_otsu(closed_img)                                                                # Otsu on closed image gives lakes
lakes_binary = closed_img < thresh_lakes                                                                         # "<" because lakes are dark

lakes_binary = morphology.opening(lakes_binary, disk(2))                                                         # minor cleanup of lake mask

#..................................1.4: Granulometry (Width Estimation)............................................

max_radius = 25
areas = []
radii = np.arange(1, max_radius + 1)

for r in radii:
    opened_river = morphology.opening(rivers_binary, disk(r))                                                    # sieving with increasing disk radius
    areas.append(np.sum(opened_river))

areas = np.array(areas)

pattern_spectrum = -np.diff(areas)                                                                               # pattern spectrum (discrete derivative)
pattern_spectrum = np.insert(pattern_spectrum, 0, 0) 

peak_radius = radii[np.argmax(pattern_spectrum)]                                                                 # calculate widths
estimated_width = peak_radius * 2

#..................................Visualization & Plotting.......................................................

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
ax = axes.ravel()

ax[0].imshow(img_gray, cmap='gray')
ax[0].set_title('Original (Dark Water)')

ax[1].imshow(closed_img, cmap='gray')
ax[1].set_title(f'Grayscale Closed (F={separation_radius})')

ax[2].imshow(rivers_gray, cmap='hot')
ax[2].set_title('Black Top-Hat (Closed - Original)')

ax[3].imshow(lakes_binary, cmap='Blues')
ax[3].set_title('Isolated Lakes')

ax[4].imshow(rivers_binary, cmap='Blues')
ax[4].set_title('Isolated Rivers')

ax[5].bar(radii, pattern_spectrum, color='teal')
ax[5].set_title('Granulometry (Pattern Spectrum)')
ax[5].set_xlabel('Disk Radius (pixels)')
ax[5].set_ylabel('Area Loss')
ax[5].axvline(peak_radius, color='red', linestyle='dashed', label=f'Peak: r={peak_radius} (Width~{estimated_width})')
ax[5].legend()

for a in ax[:5]:
    a.axis('off')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'visualizations.png'))
plt.close(fig)

def save_image(image, filename):
    if image.dtype == bool:
        image = image.astype(np.uint8) * 255
    elif np.issubdtype(image.dtype, np.floating):
        image = np.clip(image, 0, 1) * 255
    image = np.clip(image, 0, 255).astype(np.uint8)
    io.imsave(os.path.join(output_dir, filename), image, check_contrast=False)

save_image(img_rgb, 'original.png')
save_image(img_gray, 'grayscale.png')
save_image(closed_img, 'closed.png')
save_image(rivers_gray, 'rivers_grayscale.png')
save_image(rivers_binary, 'rivers_binary.png')
save_image(lakes_binary, 'lakes_binary.png')

print(f"Granulometry Analysis:")
print(f"Dominant river radius estimated at: {peak_radius} pixels.")
print(f"Typical river width estimated at: {estimated_width} pixels.")