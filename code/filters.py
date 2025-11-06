import os
import numpy as np
from common import read_img, save_img

def image_patches(image, patch_size=(16, 16)):
    """
    Given an input image and patch_size,
    return the corresponding image patches made
    by dividing up the image into patch_size sections.

    Input- image: H x W
           patch_size: a scalar tuple M, N
    Output- results: a list of images of size M x N
    """
    # TODO: Use slicing to complete the function
    output = []
    return output

def convolve(image, kernel):
    """
    Return the convolution result: image * kernel.
    Reminder to implement convolution and not cross-correlation!
    Caution: Please use zero-padding.

    Input- image: H x W
           kernel: h x w
    Output- convolve: H x W
    """
    # Flip the kernel for convolution (not cross-correlation)
    kernel_flipped = kernel[::-1, ::-1]
    
    # Get dimensions
    H, W = image.shape
    h, w = kernel.shape
    
    # Calculate padding sizes
    pad_h = h // 2
    pad_w = w // 2
    
    # Apply zero-padding
    image_padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
    
    # Initialize output image
    output = np.zeros((H, W))
    
    # Perform convolution
    for i in range(H):
        for j in range(W):
            # Extract the window from the padded image
            window = image_padded[i:i+h, j:j+w]
            # Compute the sum of element-wise multiplication
            output[i, j] = np.sum(window * kernel_flipped)
    
    return output

def edge_detection(image):
    """
    Return Ix, Iy and the gradient magnitude of the input image

    Input- image: H x W
    Output- Ix, Iy, grad_magnitude: H x W
    """
    # Fixed kx, ky based on derivative definitions
    kx = np.array([[-1, 0, 1]])  # 1 x 3 horizontal derivative kernel
    ky = np.array([[-1], [0], [1]])  # 3 x 1 vertical derivative kernel

    Ix = convolve(image, kx)
    Iy = convolve(image, ky)

    # Calculate gradient magnitude
    grad_magnitude = np.sqrt(Ix**2 + Iy**2)

    return Ix, Iy, grad_magnitude

def sobel_operator(image):
    """
    Return Gx, Gy, and the gradient magnitude.

    Input- image: H x W
    Output- Gx, Gy, grad_magnitude: H x W
    """
    # TODO: Use convolve() to complete the function
    # Define Sobel kernels (as shown in the document)
    sobel_x = np.array([[1, 0, -1],
                        [2, 0, -2],
                        [1, 0, -1]])
    
    sobel_y = np.array([[1, 2, 1],
                        [0, 0, 0],
                        [-1, -2, -1]])
    
    # Apply convolution with Sobel kernels
    Gx = convolve(image, sobel_x)
    Gy = convolve(image, sobel_y)
    
    # Calculate gradient magnitude
    grad_magnitude = np.sqrt(Gx**2 + Gy**2)
    
    return Gx, Gy, grad_magnitude


def main():
    # The main function
    img = read_img('./grace_hopper.png')
    
    """ Image Patches """
    # 暂时注释掉 Task 1 的代码
    # if not os.path.exists("./image_patches"):
    #     os.makedirs("./image_patches")

    # -- TODO Task 1: Image Patches --
    # (This part remains unchanged as it's not part of Task 2)
    # patches = image_patches(img)
    # chosen_patches = None
    # save_img(chosen_patches, "./image_patches/q1_patch.png")

    """ Convolution and Gaussian Filter """
    if not os.path.exists("./gaussian_filter"):
        os.makedirs("./gaussian_filter")

    # -- TODO Task 2: Convolution and Gaussian Filter --
    # (c) Create and apply Gaussian filter
    sigma = 0.572
    # Create 3x3 Gaussian kernel
    x = np.array([[-1, 0, 1]])
    y = np.array([[-1], [0], [1]])
    X, Y = np.meshgrid(x.flatten(), y.flatten())
    kernel_gaussian = (1 / (2 * np.pi * sigma**2)) * np.exp(-(X**2 + Y**2) / (2 * sigma**2))
    # Normalize to sum to 1
    kernel_gaussian = kernel_gaussian / np.sum(kernel_gaussian)

    filtered_gaussian = convolve(img, kernel_gaussian)
    save_img(filtered_gaussian, "./gaussian_filter/q2_gaussian.png")

    # (g) Edge detection on original and filtered images
    _, _, edge_detect = edge_detection(img)
    save_img(edge_detect, "./gaussian_filter/q3_edge.png")
    _, _, edge_with_gaussian = edge_detection(filtered_gaussian)
    save_img(edge_with_gaussian, "./gaussian_filter/q3_edge_gaussian.png")

    print("Gaussian Filter is done. ")

    # -- TODO Task 3: Sobel Operator --
    if not os.path.exists("./sobel_operator"):
        os.makedirs("./sobel_operator")
    
    Gx, Gy, edge_sobel = sobel_operator(img)
    save_img(Gx, "./sobel_operator/q2_Gx.png")
    save_img(Gy, "./sobel_operator/q2_Gy.png")
    save_img(edge_sobel, "./sobel_operator/q2_edge_sobel.png")
    print("Sobel Operator is done. ")

    # -- TODO Task 4: LoG Filter --
    if not os.path.exists("./log_filter"):
        os.makedirs("./log_filter")
    
    kernel_LoG1 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
    kernel_LoG2 = np.array([[0, 0, 3, 2, 2, 2, 3, 0, 0],
                            [0, 2, 3, 5, 5, 5, 3, 2, 0],
                            [3, 3, 5, 3, 0, 3, 5, 3, 3],
                            [2, 5, 3, -12, -23, -12, 3, 5, 2],
                            [2, 5, 0, -23, -40, -23, 0, 5, 2],
                            [2, 5, 3, -12, -23, -12, 3, 5, 2],
                            [3, 3, 5, 3, 0, 3, 5, 3, 3],
                            [0, 2, 3, 5, 5, 5, 3, 2, 0],
                            [0, 0, 3, 2, 2, 2, 3, 0, 0]])
    filtered_LoG1 = convolve(img, kernel_LoG1)
    filtered_LoG2 = convolve(img, kernel_LoG2)
    save_img(filtered_LoG1, "./log_filter/q1_LoG1.png")
    save_img(filtered_LoG2, "./log_filter/q1_LoG2.png")
    print("LoG Filter is done. ")

    # Task 4(b)
    def plot_dog_log_comparison():
        """Generate comparison plots between DoG and LoG filters"""
        try:
            # Load 1D filter data
            data = np.load('log1d.npz')
            log_50 = data['log50']
            gauss_50 = data['gauss50']
            gauss_53 = data['gauss53']
            
            # Calculate DoG
            dog = gauss_53 - gauss_50
            
            # Plot comparison
            import matplotlib.pyplot as plt
            plt.figure(figsize=(12, 4))
            
            plt.subplot(1, 3, 1)
            plt.plot(log_50, 'b-', label='LoG (σ=50)', linewidth=2)
            plt.title('Laplacian of Gaussian')
            plt.grid(True, alpha=0.3)
            plt.legend()
            
            plt.subplot(1, 3, 2)
            plt.plot(gauss_50, 'g-', label='Gauss σ=50', linewidth=2)
            plt.plot(gauss_53, 'r-', label='Gauss σ=53', linewidth=2)
            plt.title('Gaussian Filters')
            plt.grid(True, alpha=0.3)
            plt.legend()
            
            plt.subplot(1, 3, 3)
            plt.plot(dog, 'm-', label='DoG (σ=53-50)', linewidth=2)
            plt.plot(log_50, 'b--', label='LoG (σ=50)', alpha=0.7)
            plt.title('Difference of Gaussians vs LoG')
            plt.grid(True, alpha=0.3)
            plt.legend()
            
            plt.tight_layout()
            plt.savefig('./log_filter/dog_log_comparison.png', dpi=300, bbox_inches='tight')
            plt.close()
            print("DoG vs LoG comparison plot saved successfully.")
            
        except FileNotFoundError:
            print("log1d.npz file not found. Skipping DoG vs LoG comparison plot.")
        except Exception as e:
            print(f"Error generating DoG vs LoG plot: {e}")


    plot_dog_log_comparison()

    
    print("LoG Filter is done. ")

if __name__ == "__main__":
    main()