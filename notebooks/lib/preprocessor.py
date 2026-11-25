"""
Create a customizable preprocessing pipeline for numerical,
nominal, ordinal, and boolean features.

Supports configurable imputation, encoding, numerical scaling,
and handling of unknown categories.

Unspecified features are dropped by default.

Example
-------
preprocessor = create_preprocessor(
    numeric_features=["age", "income"],
    nominal_features={"gender": ["F", "M"]},
    ordinal_features={"education": ["low", "medium", "high"]},
    boolean_features=["is_student"],
)

X_train = preprocessor.fit_transform(X_train)
X_test = preprocessor.transform(X_test)
"""

import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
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
    numeric_features,
    nominal_features,
    ordinal_features,
    boolean_features,

    # Encoding
    one_hot_nominal=True,
    one_hot_ordinal=True,
    boolean_encoding="ordinal",
    drop_first=True,

    # Imputation
    numeric_imputation="median",
    nominal_imputation="most_frequent",
    ordinal_imputation="most_frequent",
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
    # Nominal features
    # ---------------------------------------------------------

    nominal_steps = []

    if nominal_imputation is not None:
        nominal_steps.append((
            "imputer",
            SimpleImputer(
                strategy=nominal_imputation,
                keep_empty_features=True,
            )
        ))

    if one_hot_nominal:
        nominal_steps.append((
            "encoder",
            OneHotEncoder(
                categories=list(nominal_features.values()),
                drop="first" if drop_first else None,
                handle_unknown=handle_unknown,
            )
        ))

    if nominal_steps:
        transformers.append((
            "nominal",
            Pipeline(nominal_steps),
            list(nominal_features)
        ))

    # ---------------------------------------------------------
    # Ordinal features
    # ---------------------------------------------------------

    ordinal_steps = []

    if ordinal_imputation is not None:
        ordinal_steps.append((
            "imputer",
            SimpleImputer(
                strategy=ordinal_imputation,
                keep_empty_features=True,
            )
        ))

    if one_hot_ordinal:
        ordinal_steps.append((
            "encoder",
            OneHotEncoder(
                categories=list(ordinal_features.values()),
                drop="first" if drop_first else None,
                handle_unknown=handle_unknown,
            )
        ))
    else:
        ordinal_steps.append((
            "encoder",
            OrdinalEncoder(
                categories=list(ordinal_features.values()),
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            )
        ))

    if ordinal_steps:
        transformers.append((
            "ordinal",
            Pipeline(ordinal_steps),
            list(ordinal_features)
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