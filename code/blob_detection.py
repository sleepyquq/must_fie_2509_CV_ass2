import os
import numpy as np
import scipy.ndimage
from common import (find_maxima, read_img, visualize_maxima, visualize_scale_space)

def gaussian_filter(image, sigma):
    """
    Given an image, apply a Gaussian filter with the input kernel size
    and standard deviation

    Input
      image: image of size HxW
      sigma: scalar standard deviation of Gaussian Kernel

    Output
      Gaussian filtered image of size HxW
    """
    H, W = image.shape
    # -- good heuristic way of setting kernel size
    kernel_size = int(2 * np.ceil(2 * sigma) + 1)
    # Ensure that the kernel size isn't too big and is odd
    kernel_size = min(kernel_size, min(H, W) // 2)
    if kernel_size % 2 == 0:
        kernel_size = kernel_size + 1
    
    # Create Gaussian kernel
    x = np.arange(-kernel_size//2, kernel_size//2 + 1)
    y = np.arange(-kernel_size//2, kernel_size//2 + 1)
    X, Y = np.meshgrid(x, y)
    kernel = np.exp(-(X**2 + Y**2) / (2 * sigma**2))
    kernel = kernel / np.sum(kernel)  # Normalize
    
    # Apply convolution with reflect padding
    output = scipy.ndimage.convolve(image, kernel, mode='reflect')
    
    return output

def main():
    image = read_img('polka.png')
    
    # Create directory for polka_detections
    if not os.path.exists("./polka_detections"):
        os.makedirs("./polka_detections")

    # -- TODO Task 8: Single-scale Blob Detection --
    # (a), (b): Detecting Polka Dots
    
    print("Detecting small polka dots")
    # -- Detect Small Circles
    sigma_1_small, sigma_2_small = 1.0, 1.6  # Parameters for small dots
    gauss_1_small = gaussian_filter(image, sigma_1_small)
    gauss_2_small = gaussian_filter(image, sigma_2_small)

    # calculate difference of gaussians
    DoG_small = gauss_2_small - gauss_1_small

    # visualize maxima
    maxima_small = find_maxima(DoG_small, k_xy=10)
    visualize_scale_space(DoG_small, sigma_1_small, sigma_2_small / sigma_1_small,
                         './polka_detections/polka_small_DoG.png')
    visualize_maxima(image, maxima_small, sigma_1_small, sigma_2_small / sigma_1_small,
                    './polka_detections/polka_small.png')

    print("Detecting large polka dots")
    # -- Detect Large Circles
    sigma_1_large, sigma_2_large = 2.0, 3.2  # Parameters for large dots
    gauss_1_large = gaussian_filter(image, sigma_1_large)
    gauss_2_large = gaussian_filter(image, sigma_2_large)

    # calculate difference of gaussians
    DoG_large = gauss_2_large - gauss_1_large

    # visualize maxima
    maxima_large = find_maxima(DoG_large, k_xy=15)  # Larger neighborhood for big dots
    visualize_scale_space(DoG_large, sigma_1_large, sigma_2_large / sigma_1_large,
                         './polka_detections/polka_large_DoG.png')
    visualize_maxima(image, maxima_large, sigma_1_large, sigma_2_large / sigma_1_large,
                    './polka_detections/polka_large.png')

    # -- TODO Task 9: Cell Counting --
    print("Detecting cells")
    # Create directory for cell_detections
    if not os.path.exists("./cell_detections"):
        os.makedirs("./cell_detections")

if __name__ == '__main__':
    main()