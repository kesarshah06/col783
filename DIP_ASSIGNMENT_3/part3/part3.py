

#..................................................part: 3........................................................

import numpy as np
import cv2
import matplotlib.pyplot as plt

image_path = "/content/sennheiser-hdb-630-audiophile-grade-noise-cancelling-wireless-headphones_16.png.webp"   #loading the image
img_bgr = cv2.imread(image_path)
if img_bgr is None:
    raise FileNotFoundError("File not Found")

img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)                                                                #converting the image to grayscale

max_dim = 512                                                                                                   # resizing the image to 512*512
h, w = img_gray.shape
scale = min(1.0, max_dim / max(h, w))
new_w = int(w * scale)
new_h = int(h * scale)
img_resized = cv2.resize(img_gray, (new_w, new_h), interpolation=cv2.INTER_AREA)

crop_h = (img_resized.shape[0] // 16) * 16
crop_w = (img_resized.shape[1] // 16) * 16
img = img_resized[:crop_h, :crop_w].astype(np.int32)

print(f"Image dimensions: {img.shape[0]} x {img.shape[1]}")

plt.figure(figsize=(6, 6))
plt.imshow(img, cmap='gray', vmin=0, vmax=255)
plt.title(f"Grayscale Test Image ({img.shape[1]}x{img.shape[0]})")
plt.axis('off')
plt.show()

#..................................................3.1: Paeth Predictor..............................................

def paeth_predictor(a, b, c):
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    elif pb <= pc:
        return b
    else:
        return c

def compute_prediction_error(image):                                                  # Error computation
    H, W = image.shape
    error = np.zeros((H, W), dtype=np.int32)

    for r in range(H):
        for c in range(W):
            if r == 0 and c == 0:
                pred = 0
            elif r == 0:
                pred = image[r, c - 1]
            elif c == 0:
                pred = image[r - 1, c]
            else:
                a = image[r, c - 1]                                                   # Left
                b = image[r - 1, c]                                                   # Above
                c_val = image[r - 1, c - 1]                                           # Above-left
                pred = paeth_predictor(a, b, c_val)
            error[r, c] = image[r, c] - pred
    return error

error_img = compute_prediction_error(img)                                             # error image

error_std = np.std(error_img)                                                         # metrics

vals, counts = np.unique(error_img, return_counts=True)                               # entropy of the error sequence
probs = counts / counts.sum()
error_entropy = -np.sum(probs * np.log2(probs))

print(f"Error Standard Deviation: {error_std:.4f}")
print(f"Error Entropy: {error_entropy:.4f} bits/symbol")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].imshow(error_img, cmap='gray', vmin=-128, vmax=128)
axes[0].set_title("Paeth Prediction Error Image")
axes[0].axis('off')

axes[1].hist(error_img.ravel(), bins=101, range=(-50, 50), color='steelblue', edgecolor='black', alpha=0.7)
axes[1].set_title(f"Error Histogram (Std: {error_std:.2f}, Entropy: {error_entropy:.2f})")
axes[1].set_xlabel("Prediction Error")
axes[1].set_ylabel("Pixel Frequency")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

#........................................recovering the image from error image....................................
def decode_prediction_error(error):
    H, W = error.shape
    reconstructed = np.zeros((H, W), dtype=np.int32)

    for r in range(H):
        for c in range(W):
            if r == 0 and c == 0:
                pred = 0
            elif r == 0:
                pred = reconstructed[r, c - 1]
            elif c == 0:
                pred = reconstructed[r - 1, c]
            else:
                a = reconstructed[r, c - 1]
                b = reconstructed[r - 1, c]
                c_val = reconstructed[r - 1, c - 1]
                pred = paeth_predictor(a, b, c_val)
            reconstructed[r, c] = pred + error[r, c]

    return np.clip(reconstructed, 0, 255).astype(np.uint8)

reconstructed_img = decode_prediction_error(error_img)

abs_diff = np.abs(img.astype(np.int32) - reconstructed_img.astype(np.int32))
max_abs_diff = np.max(abs_diff)

print(f"Maximum absolute pixel error: {max_abs_diff}")


fig, axes = plt.subplots(1, 3, figsize=(18, 6))                                                 # comparision

axes[0].imshow(img, cmap='gray', vmin=0, vmax=255)
axes[0].set_title("Original Grayscale Image")
axes[0].axis('off')

axes[1].imshow(reconstructed_img, cmap='gray', vmin=0, vmax=255)
axes[1].set_title("Reconstructed from Error Image")
axes[1].axis('off')

diff_display = axes[2].imshow(abs_diff, cmap='hot', vmin=0, vmax=1)
axes[2].set_title("Absolute Difference (|Original - Reconstructed|)")
axes[2].axis('off')
fig.colorbar(diff_display, ax=axes[2], fraction=0.046, pad=0.04)

plt.tight_layout()
plt.show()

#............................................LZW encoder and decoder..............................................
import math

def lzw_encode(data, alphabet):
    dict_size = len(alphabet)
    dictionary = { (sym,): i for i, sym in enumerate(alphabet) }

    w = ()
    compressed = []

    for c in data:
        wc = w + (c,)
        if wc in dictionary:
            w = wc
        else:
            compressed.append(dictionary[w])
            dictionary[wc] = dict_size
            dict_size += 1
            w = (c,)

    if w:
        compressed.append(dictionary[w])

    return compressed, dict_size

def lzw_decode(compressed, alphabet):
    dict_size = len(alphabet)
    dictionary = { i: (sym,) for i, sym in enumerate(alphabet) }

    if not compressed:
        return []

    w = dictionary[compressed[0]]
    result = list(w)

    for k in compressed[1:]:
        if k in dictionary:
            entry = dictionary[k]
        elif k == dict_size:
            entry = w + (w[0],)                                                            # Corner case: KwKwK
        else:
            raise ValueError(f"Bad compressed code: {k}")

        result.extend(entry)
        dictionary[dict_size] = w + (entry[0],)
        dict_size += 1
        w = entry

    return result

#......................................corner case verification test............................................
test_alphabet = [0, 1]
zero_seq = [0] * 16
encoded_zeros, final_dict_size_zeros = lzw_encode(zero_seq, test_alphabet)
decoded_zeros = lzw_decode(encoded_zeros, test_alphabet)

print(f"Original Sequence: {zero_seq}")
print(f"Encoded Indices:   {encoded_zeros}")
print(f"Decoded Matches:   {zero_seq == decoded_zeros}")

bits_per_code = math.ceil(math.log2(final_dict_size_zeros))
cr_zeros = (len(zero_seq) * 8) / (len(encoded_zeros) * bits_per_code)
print(f"Compression Ratio (zeros): {cr_zeros:.2f}x")

seq_len = 256
rep_seq = [0] * seq_len
np.random.seed(42)
rand_seq = np.random.choice([0, 1], size=seq_len).tolist()

_, dict_sz_rep = lzw_encode(rep_seq, test_alphabet)
_, dict_sz_rand = lzw_encode(rand_seq, test_alphabet)

def get_lzw_output_growth(data, alphabet):                                               # code length progression
    dict_sz = len(alphabet)
    d = { (s,): i for i, s in enumerate(alphabet) }
    w = ()
    out_len = 0
    y = []
    for c in data:
        wc = w + (c,)
        if wc in d:
            w = wc
        else:
            out_len += 1
            d[wc] = dict_sz
            dict_sz += 1
            w = (c,)
        y.append(out_len + (1 if w else 0))
    return y

growth_rep = get_lzw_output_growth(rep_seq, test_alphabet)
growth_rand = get_lzw_output_growth(rand_seq, test_alphabet)

plt.figure(figsize=(9, 4.5))
plt.plot(range(1, seq_len + 1), range(1, seq_len + 1), 'k--', label="Uncompressed (1:1 Tokens)")
plt.plot(range(1, seq_len + 1), growth_rand, 'r-', label="High-Entropy Random Binary")
plt.plot(range(1, seq_len + 1), growth_rep, 'b-', lw=2, label="All-Zeros Sequence (Corner Case)")
plt.title("LZW Token Output Count vs. Input Length")
plt.xlabel("Input Sequence Length (symbols)")
plt.ylabel("LZW Output Codes Emitted")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

#..................................applying LZW to the output of predictive coder.................................
flat_errors = error_img.flatten().tolist()
lzw_alphabet = list(range(-255, 256))

lzw_compressed, lzw_dict_size = lzw_encode(flat_errors, lzw_alphabet)
decoded_errors = lzw_decode(lzw_compressed, lzw_alphabet)
assert flat_errors == decoded_errors, "LZW roundtrip failed!"

num_pixels = img.size
orig_bits = num_pixels * 8
lzw_len = len(lzw_compressed)
code_bit_width = np.ceil(np.log2(lzw_dict_size))

vals_lzw, counts_lzw = np.unique(lzw_compressed, return_counts=True)                             # entropy of LZW codes
p_lzw = counts_lzw / counts_lzw.sum()
lzw_entropy = -np.sum(p_lzw * np.log2(p_lzw))

cr_pred_huffman = 8.0 / error_entropy                                                            # theoretical upper bounds
cr_pred_lzw = orig_bits / (lzw_len * code_bit_width)
cr_pred_lzw_huffman = orig_bits / (lzw_len * lzw_entropy)

print("=== Theoretical Upper Bounds on Compression Ratio ===")
print(f"(i)   Predictive + Huffman:              {cr_pred_huffman:.2f} : 1")
print(f"(ii)  Predictive + LZW:                  {cr_pred_lzw:.2f} : 1")
print(f"(iii) Predictive + LZW + Huffman:        {cr_pred_lzw_huffman:.2f} : 1")

match_lengths = []
temp_d = { i: 1 for i in range(len(lzw_alphabet)) }
curr_id = len(lzw_alphabet)
w_len = 1
for k in lzw_compressed:
    if k in temp_d:
        sz = temp_d[k]
    else:
        sz = w_len + 1
    match_lengths.extend([sz] * sz)
    temp_d[curr_id] = w_len + 1
    curr_id += 1
    w_len = sz

phrase_map = np.array(match_lengths[:num_pixels]).reshape(img.shape)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(np.sort(counts_lzw)[::-1], color='darkorange', lw=2)
axes[0].set_yscale('log')
axes[0].set_title(f"Rank-Ordered LZW Code Frequencies (Entropy = {lzw_entropy:.2f} bits)")
axes[0].set_xlabel("Code Rank")
axes[0].set_ylabel("Frequency (log scale)")
axes[0].grid(True, alpha=0.3)

im_map = axes[1].imshow(phrase_map, cmap='viridis')
axes[1].set_title("Spatial LZW Phrase Lengths (Longer = Better Compressed)")
axes[1].axis('off')
cbar = fig.colorbar(im_map, ax=axes[1], fraction=0.046, pad=0.04)
cbar.set_label("Matched String Length (Pixels)", rotation=270, labelpad=15)

plt.tight_layout()
plt.show()

methods = [
    "Original\n(Raw 8-bit)",
    "(i) Predictive\n+ Huffman",
    "(ii) Predictive\n+ LZW",
    "(iii) Predictive\n+ LZW + Huffman"
]
ratios = [1.0, cr_pred_huffman, cr_pred_lzw, cr_pred_lzw_huffman]
colors = ['#808080', '#2b5c8f', '#41924b', '#d95f02']

plt.figure(figsize=(8, 5))
bars = plt.bar(methods, ratios, color=colors, width=0.55, edgecolor='black', alpha=0.85)

for bar in bars:
    h = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2., h + 0.04, f"{h:.2f}:1",
             ha='center', va='bottom', fontweight='bold', fontsize=11)

plt.ylabel("Compression Ratio (Relative to Raw Image)", fontsize=11)
plt.title("Compression Efficiency Comparison Across Approaches", fontsize=12, fontweight='bold')
plt.ylim(0, max(ratios) + 0.35)
plt.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.show()