"""
Create a customizable preprocessing pipeline for numerical,
categorical, and boolean features.

Supports configurable imputation, encoding, numerical scaling,
and handling of unknown categories.

By default, uses the configured input feature groups from config.py.
Features outside the selected groups are dropped. Pass an empty list or
mapping to omit a default feature group.

Example
-------
preprocessor = create_preprocessor()

X_train = preprocessor.fit_transform(X_train)
X_test = preprocessor.transform(X_test)

To customize the feature groups, pass them explicitly:

preprocessor = create_preprocessor(
    numeric_features=["age", "income"],
    categorical_features={
        "gender": ["F", "M"],
        "education": ["low", "medium", "high"],
    },
    boolean_features=["is_student"],
)
"""

import numpy as np

from notebooks.config import (
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    FunctionTransformer,
)


def create_preprocessor(
    *,
    # Features
    numeric_features=NUMERIC_FEATURES,
    categorical_features=CATEGORICAL_FEATURES,
    boolean_features=BOOLEAN_FEATURES,

    # Encoding
    one_hot_categorical=True,
    boolean_encoding="ordinal",
    drop_first=True,

    # Imputation
    numeric_imputation="median",
    categorical_imputation="most_frequent",
    boolean_imputation="most_frequent",

    # Scaling
    scale_numeric=False,

    # Polynomial features
    polynomial_degree=None,
    polynomial_interaction_only=False,

    # Unknown categories
    handle_unknown="ignore",

    # Unspecified features
    remainder="drop",

):
    transformers = []


    # ---------------------------------------------------------
    # Numerical features
    # ---------------------------------------------------------

    numeric_steps = []

    if numeric_imputation is not None:
        numeric_steps.append((
            "imputer",
            SimpleImputer(strategy=numeric_imputation)
        ))

    if polynomial_degree is not None:
        numeric_steps.append((
            "polynomial",
            PolynomialFeatures(
                degree=polynomial_degree,
                interaction_only=polynomial_interaction_only,
                include_bias=False,
            )
        ))

    if scale_numeric:
        numeric_steps.append((
            "scaler",
            StandardScaler()
        ))

    if numeric_features:
        transformers.append((
            "numeric",
            Pipeline(numeric_steps) if numeric_steps else "passthrough",
            numeric_features
        ))

    # ---------------------------------------------------------
    # Categorical features
    # ---------------------------------------------------------

    categorical_steps = []

    if categorical_imputation is not None:
        categorical_steps.append((
            "imputer",
            SimpleImputer(
                strategy=categorical_imputation,
                keep_empty_features=True,
            )
        ))

    if one_hot_categorical:
        categorical_steps.append((
            "encoder",
            OneHotEncoder(
                categories=list(categorical_features.values()),
                drop="first" if drop_first else None,
                handle_unknown=handle_unknown,
            )
        ))

    if categorical_features and categorical_steps:
        transformers.append((
            "categorical",
            Pipeline(categorical_steps),
            list(categorical_features)
        ))

    # ---------------------------------------------------------
    # Boolean features
    # ---------------------------------------------------------

    boolean_steps = []

    if boolean_imputation is not None:
        boolean_steps.append((
            "to_object",
            FunctionTransformer(
                np.asarray,
                kw_args={"dtype": object},
                feature_names_out="one-to-one",
            )
        ))

        boolean_steps.append((
            "imputer",
            SimpleImputer(
                strategy=boolean_imputation,
                keep_empty_features=True,
            )
        ))

    if boolean_encoding == "ordinal":
        boolean_steps.append((
            "encoder",
            OrdinalEncoder(
                categories=[[False, True]] * len(boolean_features),
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            )
        ))

    elif boolean_encoding == "onehot":
        boolean_steps.append((
            "encoder",
            OneHotEncoder(
                categories=[[False, True]] * len(boolean_features),
                drop="first" if drop_first else None,
                handle_unknown=handle_unknown,
            )
        ))

    elif boolean_encoding != "passthrough":
        raise ValueError(
            "boolean_encoding must be 'ordinal', 'onehot', or 'passthrough'."
        )

    if boolean_steps:
        transformers.append((
            "boolean",
            Pipeline(boolean_steps),
            boolean_features
        ))

    # ---------------------------------------------------------
    # Combine
    # ---------------------------------------------------------

    return ColumnTransformer(
        transformers=transformers,
        remainder=remainder,
        verbose_feature_names_out=False,
    )



# wrapper class
class ConfigurablePreprocessor(BaseEstimator, TransformerMixin):

    def __init__(
        self,
        *,
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        boolean_features=BOOLEAN_FEATURES,
        one_hot_categorical=True,
        boolean_encoding="ordinal",
        drop_first=True,
        numeric_imputation="median",
        categorical_imputation="most_frequent",
        boolean_imputation="most_frequent",
        scale_numeric=False,
        polynomial_degree=None,
        polynomial_interaction_only=False,
        handle_unknown="ignore",
        remainder="drop",
    ):
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features
        self.boolean_features = boolean_features
        self.one_hot_categorical = one_hot_categorical
        self.boolean_encoding = boolean_encoding
        self.drop_first = drop_first
        self.numeric_imputation = numeric_imputation
        self.categorical_imputation = categorical_imputation
        self.boolean_imputation = boolean_imputation
        self.scale_numeric = scale_numeric
        self.polynomial_degree = polynomial_degree
        self.polynomial_interaction_only = polynomial_interaction_only
        self.handle_unknown = handle_unknown
        self.remainder = remainder

    def fit(self, X, y=None):
        self.preprocessor_ = create_preprocessor(
            numeric_features=self.numeric_features,
            categorical_features=self.categorical_features,
            boolean_features=self.boolean_features,
            one_hot_categorical=self.one_hot_categorical,
            boolean_encoding=self.boolean_encoding,
            drop_first=self.drop_first,
            numeric_imputation=self.numeric_imputation,
            categorical_imputation=self.categorical_imputation,
            boolean_imputation=self.boolean_imputation,
            scale_numeric=self.scale_numeric,
            polynomial_degree=self.polynomial_degree,
            polynomial_interaction_only=self.polynomial_interaction_only,
            handle_unknown=self.handle_unknown,
            remainder=self.remainder,
        )

        self.preprocessor_.fit(X, y)
        return self

    def transform(self, X):
        return self.preprocessor_.transform(X)

    def get_feature_names_out(self, input_features=None):
        return self.preprocessor_.get_feature_names_out(input_features)