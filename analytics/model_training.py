import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Configuration Constants
IMG_WIDTH, IMG_HEIGHT = 28, 28
INPUT_OFFSET = 16  # Standard MNIST binary file offset
MAGIC_NUMBER_OUTPUT = "1337" # A unique identifier for our file format

def parse_arguments():
    parser = argparse.ArgumentParser(description="Train Autoencoder and export latent vectors for Go Engine.")
    
    # Paths setup relative to the analytics/ folder
    parser.add_argument('--dataset', type=str, default='../data/input.dat', help='Path to input binary dataset')
    parser.add_argument('--query', type=str, default='../data/query.dat', help='Path to query binary dataset')
    
    # Output paths
    parser.add_argument('--out-dataset', type=str, default='../engine/encoder_pf.dat', help='Output path for processed dataset vectors')
    parser.add_argument('--out-query', type=str, default='../engine/encoder_qf.dat', help='Output path for processed query vectors')
    
    # Model Hyperparameters
    parser.add_argument('--latent-dim', type=int, default=20, help='Dimension of the latent space')
    parser.add_argument('--epochs', type=int, default=7, help='Training epochs')
    parser.add_argument('--batch-size', type=int, default=64, help='Training batch size')
    
    return parser.parse_args()

def load_binary_images(filepath, width, height, max_images=60000):
    """
    Reads MNIST-style binary files.
    """
    if not os.path.exists(filepath):
        print(f"Error: File {filepath} not found.")
        return np.array([])

    try:
        # Calculate file size to determine actual number of images if less than max
        file_size = os.path.getsize(filepath)
        total_pixels = file_size - INPUT_OFFSET
        pixels_per_image = width * height
        num_images = min(total_pixels // pixels_per_image, max_images)

        print(f"Loading {num_images} images from {filepath}...")
        
        with open(filepath, mode='rb') as f:
            data = np.fromfile(f, dtype=np.uint8, count=num_images * width * height, offset=INPUT_OFFSET)
            data = data.reshape(num_images, width, height, 1)
            
        return data.astype('float32') / 255.0
    except Exception as e:
        print(f"Failed to load data: {e}")
        return np.array([])

class ConvolutionalAutoencoder(models.Model):
    def __init__(self, latent_dim):
        super(ConvolutionalAutoencoder, self).__init__()
        self.latent_dim = latent_dim

        # Encoder
        self.encoder = models.Sequential([
            layers.InputLayer(input_shape=(28, 28, 1)),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same', strides=2),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same', strides=2),
            layers.Flatten(),
            layers.Dense(latent_dim)
        ], name="encoder")

        # Decoder (Mirrored structure)
        self.decoder = models.Sequential([
            layers.InputLayer(input_shape=(latent_dim,)),
            layers.Dense(7 * 7 * 64, activation='relu'),
            layers.Reshape((7, 7, 64)),
            layers.Conv2DTranspose(64, (3, 3), activation='relu', padding='same', strides=2),
            layers.Conv2DTranspose(32, (3, 3), activation='relu', padding='same', strides=2),
            layers.Conv2DTranspose(1, (3, 3), activation='sigmoid', padding='same')
        ], name="decoder")

    def call(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

    def encode(self, x):
        return self.encoder(x)

def export_vectors_to_text(vectors, filepath, magic_num, latent_dim):
    """
    Exports vectors to a space-separated text file compatible with the Go Engine.
    Header Format: MAGIC_NUM COUNT DIMENSIONS
    """
    count = len(vectors)
    print(f"Exporting {count} vectors to {filepath}...")
    
    try:
        with open(filepath, 'w') as f:
            # Write Header
            f.write(f"{magic_num} {count} {latent_dim}\n")
            
            # Write Vectors
            # Optimization: Using numpy formatting is faster than loop
            for vector in vectors:
                # Flatten and convert to string with space delimiter
                line = " ".join([f"{x:.6f}" for x in vector.flatten()])
                f.write(line + "\n")
                
        print("Export complete.")
    except IOError as e:
        print(f"Error writing file: {e}")

def save_reconstruction_plot(original, decoded, filename="reconstruction_preview.png"):
    n = 10
    plt.figure(figsize=(20, 4))
    for i in range(n):
        # Display original
        ax = plt.subplot(2, n, i + 1)
        plt.imshow(original[i].reshape(28, 28), cmap='gray')
        plt.title("Original")
        plt.axis("off")

        # Display reconstruction
        ax = plt.subplot(2, n, i + 1 + n)
        plt.imshow(decoded[i].reshape(28, 28), cmap='gray')
        plt.title("Reconstructed")
        plt.axis("off")
    
    plt.savefig(filename)
    print(f"Saved reconstruction preview to {filename}")
    plt.close()

if __name__ == "__main__":
    args = parse_arguments()

    # 1. Load Data
    images = load_binary_images(args.dataset, IMG_WIDTH, IMG_HEIGHT, max_images=60000)
    queries = load_binary_images(args.query, IMG_WIDTH, IMG_HEIGHT, max_images=100)

    if len(images) == 0:
        print("No data found. Exiting.")
        exit(1)

    # 2. Split Data
    # Using a subset for validation to simulate a real training pipeline
    train_data, val_data = train_test_split(images, test_size=0.1, random_state=42)

    # 3. Initialize & Train Model
    print(f"Initializing Autoencoder (Latent Dim: {args.latent_dim})...")
    autoencoder = ConvolutionalAutoencoder(latent_dim=args.latent_dim)
    autoencoder.compile(optimizer='adam', loss='mse')

    print("Starting Training...")
    history = autoencoder.fit(
        train_data, train_data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        shuffle=True,
        validation_data=(val_data, val_data),
        verbose=1
    )

    # 4. Inference (Feature Extraction)
    print("Extracting latent features...")
    # Encoding the full dataset for the search engine
    encoded_dataset = autoencoder.encode(images).numpy()
    encoded_queries = autoencoder.encode(queries).numpy()

    # 5. Export for Go Engine
    # Ensuring output directory exists
    os.makedirs(os.path.dirname(args.out_dataset), exist_ok=True)
    
    export_vectors_to_text(encoded_dataset, args.out_dataset, MAGIC_NUMBER_OUTPUT, args.latent_dim)
    export_vectors_to_text(encoded_queries, args.out_query, MAGIC_NUMBER_OUTPUT, args.latent_dim)

    # 6. Quality Check (Save image instead of blocking UI)
    decoded_imgs = autoencoder.predict(val_data[:10])
    save_reconstruction_plot(val_data[:10], decoded_imgs)
    
    print("Pipeline finished successfully.")