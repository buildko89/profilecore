def quantification_type_1_spec():
    return {
        "method": "Hayashi-style Type I using linear regression with dummy-coded categorical variables",
        "current_implementation": [
            "Fit is performed with one dummy category dropped per item to avoid multicollinearity.",
            "All category scores are reconstructed by assigning 0 to dropped categories before centering.",
            "Category scores are centered by subtracting the item-level weighted mean.",
        ],
        "strict_quantification_gap": [
            "Strict constrained least squares is not yet implemented.",
            "Explicit category score constraints are reconstructed after linear regression rather than solved directly.",
            "Multi-target and formal range/contribution diagnostics are not yet implemented.",
        ],
        "implemented_diagnostics": [
            "Weighted mean of category scores by item.",
            "Category count by item.",
            "Dropped baseline category per item.",
        ],
    }


def quantification_type_2_spec():
    return {
        "method": "Hayashi-style Type II using logistic regression",
        "current_implementation": [
            "Binary and multiclass classification use logistic regression coefficients.",
            "Classification metrics include training, train/test split, and cross-validation when possible.",
        ],
        "strict_quantification_gap": [
            "Classical discriminant-score optimization for Quantification Type II is not yet implemented.",
            "Category scores are logistic regression coefficients, not strict Hayashi Type II category scores.",
            "Canonical correlation style diagnostics are not yet implemented.",
        ],
        "implemented_diagnostics": [
            "Class distribution.",
            "Confusion matrix.",
            "Weighted precision, recall, and F1.",
        ],
    }
