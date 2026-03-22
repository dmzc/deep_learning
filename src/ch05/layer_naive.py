class MulLayer:
    def __init__(self):
        self.x = None
        self.y = None

    def forward(self, x, y):
        self.x = x
        self.y = y
        return x * y

    def backword(self, dout):
        # return dx, dy
        return dout * self.y, dout * self.x


class AddLayer:
    def __init__(self):
        pass

    def forward(self, x, y):
        return x + y

    def backword(self, dout):
        return dout * 1, dout * 1


if __name__ == "__main__":
    apple = 100
    apple_num = 2
    orange = 150
    orange_num = 3
    tax = 1.1
    mul_apple_layer = MulLayer()
    mul_orange_layer = MulLayer()
    add_layer = AddLayer()
    mul_tax_layer = MulLayer()

    # forward
    apple_price = mul_apple_layer.forward(apple, apple_num)
    orange_price = mul_orange_layer.forward(orange, orange_num)
    all_price = add_layer.forward(apple_price, orange_price)
    price = mul_tax_layer.forward(all_price, tax)

    # backword

    dprice = 1
    dall_price, dtax = mul_tax_layer.backword(dprice)
    dapple_price, dorange_price = add_layer.backword(dall_price)
    dorange, dorange_num = mul_orange_layer.backword(dorange_price)
    dapple, dapple_num = mul_apple_layer.backword(dorange_price)
    print(price)
    print(
        dapple,
        dapple_num,
        dorange,
        dorange_num,
        dapple_price,
        dorange_price,
        dall_price,
        dtax,
    )
