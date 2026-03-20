# 函数导数


from commons.activation_funtions import sigmoid


# sigmod函数的导数
def sigmoid_grad(x):
    return (1.0 - sigmoid(x)) * sigmoid(x)
