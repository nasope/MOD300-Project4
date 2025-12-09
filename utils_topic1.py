"""
Functions for Topic 1.
"""
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from mw_plot import MWSkyMap
import numpy as np
# Tasks 1-2
def skymap(center, radius, background):
    """
    Plot a Milky Way sky map for the given center, radius, and background.

    Args:
        str: center
        int: radius
        str: background

    Returns:
        matplotlib.figure.Figure: A plot of the skymap
    """
    mw1 = MWSkyMap(
        center=center,
        radius=radius,
        background=background,
    )
    fig, ax = plt.subplots(figsize=(5, 5))
    mw1.transform(ax)
    plt.title(f"Center: {center}, Radius: {radius[0]} arcsec")
    plt.show()
    return fig

# Task 3
def plot_to_rgb(fig):
    """
    Convert a Matplotlib figure to an RGB numpy array

    Args:
        matplotlib.figure.Figure: A plot of the skymap
    Returns:
        np.ndarray: 3D-array containing rgb values of a picture in the shape (height, width, 3)
    """
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.canvas.draw()
    buffer = fig.canvas.buffer_rgba()
    width, height = fig.canvas.get_width_height()
    rgba = np.frombuffer(buffer, dtype=np.uint8).reshape((height, width, 4))
    return rgba[:, :, :3]

# Task 4
def encode_to_features(rgba):
    """
    Flatten an RGB numpy array into a normalized feature matrix.

    Args:
        np.ndarray: 3D-array containing rgb values of a picture in the shape (height, width, 3)
    Returns:
        tuple[np.ndarray, tuple[int, int]]:
            features shaped (height*width, 3) for clustering.
            (height, width) so we can reshape labels.
    """
    h, w, _ = rgba.shape
    f = rgba.reshape(-1, 3).astype(np.float32) / 255.0
    return f, (h, w)

# Task 5
def cluster_kmeans(features, image_shape, n_clusters=4, random_state=0):
    """
    Run K-Means, reshape labels to the original image, optionally display the result.

    Args:
        np.ndarray: features (N, 3).
        tuple[int, int]: (height, width) so labels can be reshaped.
        n_clusters (int): Number of clusters, default is 4.
        random_state (int): RNG seedm, default is 0.
    Returns:
        np.ndarray: 2D-array containing cluster data for each pixel in the shape (height, width)
    """
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")
    labels = model.fit_predict(features)
    label_img = labels.reshape(image_shape)
    plt.figure(figsize=(5, 5))
    plt.imshow(label_img, cmap="tab20")
    plt.title(f"K-Means clusters (k={n_clusters})")
    plt.show()
    return label_img

# Task 6
def overlay_clusters(rgb_array, label_img, title=None):
    """
    Overlay K-means clusters as colored contours on top of the original RGB image.

    Args:
        np.ndarray: 3D-array containing rgb values of a picture in the shape (height, width, 3)
        np.ndarray: 2D-array containing cluster data for each pixel in the shape (height, width)
        str: Title for the plot.
    """

    plt.figure(figsize=(6, 6))
    plt.imshow(rgb_array)
    plt.axis("off")

    n_clusters = int(label_img.max()) + 1
    cmap = plt.get_cmap("tab20")
    for i in range(n_clusters):
        mask = (label_img == i).astype(float)
        color = cmap(i % 20)
        plt.contour(mask, levels=[0.5], colors=[color], linewidths=0.8)

    if title:
        plt.title(title)
    plt.show()


# Task 7
def task7_tests(rgb_array, tests):
    """
    Testing different numbers of clusters, repeat clustering and overlay for every test.

    Args:
        np.ndarray: 3D-Array containing rgb values of a picture in the shape (height, width, 3)
        tuple[int]: Different number of clusters to test.
    """
    for k in tests:
        features, dims = encode_to_features(rgb_array)
        label_img = cluster_kmeans(features, dims, n_clusters=k)
        overlay_clusters(rgb_array, label_img, title=f"Overlayed clusters (k={k})")
