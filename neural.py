# Neural Style Transfer in Google Colab
# Run each cell step by step

import tensorflow as tf
import tensorflow_hub as hub
import matplotlib.pyplot as plt
import numpy as np
import PIL.Image

# Function to load and preprocess images
def load_image(path, max_dim=512):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3)
    img = tf.image.convert_image_dtype(img, tf.float32)

    shape = tf.cast(tf.shape(img)[:-1], tf.float32)
    long_dim = max(shape)
    scale = max_dim / long_dim

    new_shape = tf.cast(shape * scale, tf.int32)
    img = tf.image.resize(img, new_shape)
    img = img[tf.newaxis, :]
    return img

# Display image
def imshow(image, title=None):
    if len(image.shape) > 3:
        image = tf.squeeze(image, axis=0)
    plt.imshow(image)
    if title:
        plt.title(title)
    plt.axis("off")

# Upload images from your computer
from google.colab import files
uploaded = files.upload()  # Upload content and style images

# Check if two files were uploaded
if len(uploaded) < 2:
    print("Please upload both a content image and a style image.")
else:
    content_path = list(uploaded.keys())[0]   # first file as content
    style_path = list(uploaded.keys())[1]     # second file as style

    content_image = load_image(content_path)
    style_image = load_image(style_path)

    # Load pre-trained model from TF Hub
    hub_model = hub.load('https://tfhub.dev/google/magenta/arbitrary-image-stylization-v1-256/2')

    # Apply Neural Style Transfer
    stylized_image = hub_model(tf.constant(content_image), tf.constant(style_image))[0]

    # Show all images
    plt.figure(figsize=(15, 10))

    plt.subplot(1, 3, 1)
    imshow(content_image, "Content Image")

    plt.subplot(1, 3, 2)
    imshow(style_image, "Style Image")

    plt.subplot(1, 3, 3)
    imshow(stylized_image, "Stylized Output")

    plt.show()

    # Save final image
    stylized_img = tf.image.convert_image_dtype(stylized_image[0], dtype=tf.uint8)
    PIL.Image.fromarray(stylized_img.numpy()).save("stylized_output.jpg")

    print("✅ Stylized image saved as stylized_output.jpg")