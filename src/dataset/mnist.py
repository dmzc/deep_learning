# coding: utf-8
try:
    import urllib.request
except ImportError:
    raise ImportError("You should use Python 3.x")
import os.path
import gzip
import pickle
import os
import numpy as np

"""
MNIST数据集

所有图片的纯像素数据以idx3格式存储，所有图片按纯像素拼接到一起，有一个16自己的文
件头，规定了魔数(数据类型、维度数)、图片数量、图片高度、图片宽度

所有标签以idx1格式存储，所有标签按顺序拼接到一起，有一个8自己的文件头，规定了魔
数(数据类型、维度数)、标签数量
"""
url_base = "https://ossci-datasets.s3.amazonaws.com/mnist/"
key_file = {
    "train_img": "train-images-idx3-ubyte.gz",
    "train_label": "train-labels-idx1-ubyte.gz",
    "test_img": "t10k-images-idx3-ubyte.gz",
    "test_label": "t10k-labels-idx1-ubyte.gz",
}

dataset_dir = os.path.dirname(os.path.abspath(__file__))
save_file = dataset_dir + "/mnist.pkl"

# 训练集图片数量
train_num = 60000
# 测试集图片数量
test_num = 10000
# 图像维度
img_dim = (1, 28, 28)
# 图片大小，一个灰度像素用一个字节存储，所以共28*28=784个字节
img_size = 784


def _download(file_name):
    file_path = dataset_dir + "/" + file_name
    if os.path.exists(file_path):
        return
    print("Downloading " + file_name + " ... ")
    urllib.request.urlretrieve(url_base + file_name, file_path)
    print("Done")


def download_mnist():
    for v in key_file.values():
        _download(v)


def _load_label(file_name):
    file_path = dataset_dir + "/" + file_name

    print("Converting " + file_name + " to NumPy Array ...")
    with gzip.open(file_path, "rb") as f:
        # idx1格式文件，8字节后就是标签数据，一个标签用一个字节存储
        labels = np.frombuffer(f.read(), np.uint8, offset=8)
    print("Done")

    return labels


def _load_img(file_name):
    file_path = dataset_dir + "/" + file_name

    print("Converting " + file_name + " to NumPy Array ...")
    # idx3格式文件，16字节后就是纯像素数据，一个图片占img_size个字节(28*28)个字节
    with gzip.open(file_path, "rb") as f:
        data = np.frombuffer(f.read(), np.uint8, offset=16)
    # -1代表自动计算行数（矩阵行数）， img_size代表每个图片的字节数（矩阵列数）
    data = data.reshape(-1, img_size)
    print("Done")
    return data


def init_mnist():
    # 下载原始数据集数据，如果已经下载过，则不下载
    download_mnist()
    # 原始数据集转换为NumPy数组，img转换为矩阵，行数为图片数据，列数为图片大小（28*28）
    # label转换为向量，每个元素为对应图片的标签（0-9）
    dataset = {}
    dataset["train_img"] = _load_img(key_file["train_img"])
    dataset["train_label"] = _load_label(key_file["train_label"])
    dataset["test_img"] = _load_img(key_file["test_img"])
    dataset["test_label"] = _load_label(key_file["test_label"])
    print("Creating pickle file ...")
    print("train_img:", dataset["train_img"].shape)
    print("train_label:", dataset["train_label"].shape)
    print("test_img:", dataset["test_img"].shape)
    print("test_label:", dataset["test_label"].shape)
    with open(save_file, "wb") as f:
        pickle.dump(dataset, f, -1)
    print("Done!")


def _change_one_hot_label(X):
    T = np.zeros((X.size, 10))
    for idx, row in enumerate(T):
        row[X[idx]] = 1

    return T


def load_mnist(normalize=True, flatten=True, one_hot_label=False):
    """读入MNIST数据集

    Parameters
    ----------
    normalize : 将图像的像素值正规化为0.0~1.0
    one_hot_label :
        one_hot_label为True的情况下，标签作为one-hot数组返回
        one-hot数组是指[0,0,1,0,0,0,0,0,0,0]这样的数组
    flatten : 是否将图像展开为一维数组

    Returns
    -------
    (训练图像, 训练标签), (测试图像, 测试标签)
    """
    if not os.path.exists(save_file):
        init_mnist()

    with open(save_file, "rb") as f:
        dataset = pickle.load(f)

    if normalize:
        for key in ("train_img", "test_img"):
            dataset[key] = dataset[key].astype(np.float32)
            dataset[key] /= 255.0

    if one_hot_label:
        dataset["train_label"] = _change_one_hot_label(dataset["train_label"])
        dataset["test_label"] = _change_one_hot_label(dataset["test_label"])

    #  为true时，就是60000*788的格式，为false时，就是60000*1*28*28的格式，适用于卷积网络
    if not flatten:
        for key in ("train_img", "test_img"):
            dataset[key] = dataset[key].reshape(-1, 1, 28, 28)

    return (dataset["train_img"], dataset["train_label"]), (
        dataset["test_img"],
        dataset["test_label"],
    )


if __name__ == "__main__":
    init_mnist()
