import numpy as np
from PIL import Image
import sys, os

sys.path.append(os.pardir)
from dataset.mnist import load_mnist


def show_img(img):
    pil_img = Image.fromarray(img)
    pil_img.show()


if __name__ == "__main__":
    (x_train, t_train), (x_test, t_test) = load_mnist(
        flatten=True, normalize=False, one_hot_label=False
    )
    img = x_train[445]
    print(t_train[445])
    img = img.reshape(28, 28)
    show_img(img)
