from sklearn.preprocessing import LabelEncoder
from notebooks.lib.config import DEFAULT_TARGET_ORDER


def encode_target(y):
    encoder = LabelEncoder()
    encoder.fit(DEFAULT_TARGET_ORDER)

    return encoder.transform(y), encoder