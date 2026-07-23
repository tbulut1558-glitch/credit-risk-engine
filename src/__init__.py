"""
Corporate Credit Risk Decision Engine
--------------------------------------
Source package containing the functional modules that power the platform:

- security          : company identifier anonymization utilities
- preprocessor       : synthetic data generation, ratio computation, feature engineering
- model              : model training, prediction, evaluation, and persistence
- explainability     : SHAP-based explainability and decision recommendation logic

All modules follow a purely functional design: no classes are defined in this
codebase. Third-party library objects (e.g. scikit-learn estimators) are treated
as opaque data structures passed between pure functions.
"""

__version__: str = "1.0.0"
