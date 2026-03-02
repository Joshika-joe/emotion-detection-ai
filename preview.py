import matplotlib.pyplot as plt
import os
import cv2

# path to one emotion folder
folder = "train/happy"

# pick first image
img_name = os.listdir(folder)[0]
img_path = os.path.join(folder, img_name)

# read image
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

plt.imshow(img, cmap="gray")
plt.title("Sample Emotion: Happy")
plt.axis("off")
plt.show()