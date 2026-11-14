from sklearn.preprocessing import LabelEncoder
from notebooks.lib.config import TARGET_ORDER


def encode_target(y):
    encoder = LabelEncoder()
    encoder.fit(TARGET_ORDER)

    return encoder.transform(y), encoder