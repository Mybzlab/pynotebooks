import cv2
import numpy as np
import os

def create_binary_mask(image_path):
    # Read the image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error: Could not read image {image_path}")
        return

    # Calculate the threshold value (50% of max value)
    thresh_val = 0.5 * 255

    # Apply the threshold and invert the mask
    _, mask = cv2.threshold(img, thresh_val, 255, cv2.THRESH_BINARY)
    mask = cv2.bitwise_not(mask)

    # Discard all rows that contain only black pixels (0) in the inverted mask
    mask = mask[~np.all(mask == 0, axis=1)]

    # Save the mask in the current folder
    base = os.path.basename(image_path)
    name, ext = os.path.splitext(base)
    mask_filename = f"1_Preprocessing/{name}_binary_mask.png"
    cv2.imwrite(mask_filename, mask)
    print(f"Binary mask saved as {mask_filename}")

def find_center_of_mass(mask):
    """
    Finds the center of mass row index of the insect in the binary mask.
    The mass per row is defined as (number of white pixels in the row)^2.
    Returns the row index as a percentage (0-100%) of the mask height corresponding to the 50th percentile of the cumulative mass distribution.
    """
    # Calculate mass per row (number of white pixels squared)
    row_masses = np.sum(mask == 255, axis=1) ** 2
    total_mass = np.sum(row_masses)
    if total_mass == 0:
        print("No mass found in mask.")
        return None

    # Compute cumulative mass distribution
    cumulative_mass = np.cumsum(row_masses)
    # Find the row where cumulative mass reaches or exceeds 50% of total mass
    median_mass_row = np.searchsorted(cumulative_mass, 0.5 * total_mass)
    # Convert row index to percentage of mask height
    row_percentage = (median_mass_row / mask.shape[0]) * 100
    return row_percentage

def main():
    # Example usage: replace 'input_image.png' with your image file
    create_binary_mask('1_Preprocessing/carpenter.jpg')
    mask = cv2.imread('1_Preprocessing/carpenter_binary_mask.png', cv2.IMREAD_GRAYSCALE)
    com_row = find_center_of_mass(mask)
    print(f"Center of mass row (50th percentile): {com_row}")

    create_binary_mask('1_Preprocessing/firebug.jpg')
    mask = cv2.imread('1_Preprocessing/firebug_binary_mask.png', cv2.IMREAD_GRAYSCALE)
    com_row = find_center_of_mass(mask)
    print(f"Center of mass row (50th percentile): {com_row}")

if __name__ == '__main__':
    main()