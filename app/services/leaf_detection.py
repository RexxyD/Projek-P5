import numpy as np

def detect_leaf(segmented, labels):
    h, w, _ = segmented.shape

    # Cari cluster paling hijau
    centers = np.unique(segmented.reshape(-1, 3), axis=0)
    green_score = centers[:,1] - (centers[:,0] + centers[:,2]) / 2
    leaf_cluster = np.argmax(green_score)

    labels_2d = labels.reshape((h, w))
    leaf_mask = (labels_2d == leaf_cluster).astype(np.uint8) * 255

    # Nilai kehijauan pixel
    flat_seg = segmented.reshape(-1, 3)
    green_strength = flat_seg[:,1] - ((flat_seg[:,0] + flat_seg[:,2]) / 2)
    green_strength = green_strength.reshape((h, w))

    healthy = (green_strength > 20).astype(np.uint8) * leaf_mask
    sick = (green_strength <= 20).astype(np.uint8) * leaf_mask

    result = np.zeros((h, w, 3), dtype=np.uint8)
    result[healthy == 255] = [0, 255, 0]
    result[sick == 255] = [0, 0, 255]

    return result
