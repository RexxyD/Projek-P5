import cv2
import numpy as np

def segment_image_kmeans(image, k=5, return_centers=False):
    pixel_values = image.reshape((-1, 3))
    pixel_values = np.float32(pixel_values)

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        200,
        0.1
    )

    compactness, labels, centers = cv2.kmeans(
        pixel_values,
        k,
        None,
        criteria,
        20,
        cv2.KMEANS_PP_CENTERS
    )

    centers = np.uint8(centers)

    segmented = centers[labels.flatten()]
    segmented = segmented.reshape(image.shape)

    if return_centers:
        return segmented, labels, centers
    else:
        return segmented, labels
