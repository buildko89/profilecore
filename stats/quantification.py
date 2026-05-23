import pandas as pd
import numpy as np
import math
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    make_scorer,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split
from profilecore.core.module import AnalysisModule
from profilecore.stats.quantification_spec import quantification_type_1_spec, quantification_type_2_spec

class QuantificationModule(AnalysisModule):
    """
    Implements Hayashi's Quantification Method Type I & II.
    Type I: Regression (Continuous Target)
    Type II: Discriminant Analysis (Categorical Target)
    """
    high_cardinality_threshold = 20
    enable_train_test_split = True
    test_size = 0.25
    random_state = 42
    enable_cross_validation = True
    cv_folds = 5
    
    def run_type_1(self, input_key: str, target_col: str, feature_cols: list):
        df = self.context.get_data(input_key)
        if df is None:
            self.context.add_warning(f"Type I skipped: dataframe '{input_key}' was not found.")
            return
        
        self.log(f"Running Quantification Method Type I on {target_col}")
        clean_df = self._prepare_model_frame(df, target_col, feature_cols, "Type I")
        if clean_df is None:
            return

        if len(clean_df) < 2:
            self._skip("quant1", target_col, "Type I requires at least 2 valid rows.")
            return
        
        # 1. Create dummy variables for ALL categories (not dropping yet)
        X_all = pd.get_dummies(clean_df[feature_cols], columns=feature_cols)
        y = clean_df[target_col]
        
        # 2. To solve multicollinearity while keeping Hayashi's style:
        # We drop one category per item to fit, then reconstruct
        X_fit = pd.get_dummies(clean_df[feature_cols], columns=feature_cols, drop_first=True)
        if X_fit.shape[1] == 0:
            self._skip("quant1", target_col, "Type I has no usable dummy features.")
            return

        model = LinearRegression()
        model.fit(X_fit, y)
        y_pred = model.predict(X_fit)
        
        # 3. Reconstruct all category scores
        # Start with 0 for dropped categories, and coefficients for others
        coef_dict = dict(zip(X_fit.columns, model.coef_))
        
        all_results = []
        diagnostics = []
        total_intercept = model.intercept_
        
        for col in feature_cols:
            # Get all categories for this item
            cats = [c for c in X_all.columns if c.startswith(f"{col}_")]
            if not cats:
                continue
            # The first category was dropped in X_fit
            dropped_cat = cats[0]
            other_cats = cats[1:]
            
            # Temporary scores (dropped=0)
            temp_scores = {cat: coef_dict.get(cat, 0.0) for cat in cats}
            
            # Calculate weighted mean for normalization
            weights = clean_df[col].value_counts(normalize=True)
            # weights index might be the original values, map them to dummy column names
            # Note: This assumes categories in get_dummies match value_counts order or naming
            weighted_sum = 0
            for val, weight in weights.items():
                cat_name = f"{col}_{val}"
                weighted_sum += temp_scores.get(cat_name, 0.0) * weight
            
            # Normalize: Subtract weighted mean from each score and add to intercept
            normalized_values = []
            for cat in cats:
                normalized_score = temp_scores[cat] - weighted_sum
                normalized_values.append(normalized_score)
                all_results.append({
                    'Item': col,
                    'Category': cat.replace(f"{col}_", ""),
                    'Score': normalized_score
                })

            diagnostics.append({
                "item": col,
                "category_count": len(cats),
                "dropped_category": dropped_cat.replace(f"{col}_", ""),
                "weighted_mean_before_centering": float(weighted_sum),
                "score_min": float(min(normalized_values)) if normalized_values else 0.0,
                "score_max": float(max(normalized_values)) if normalized_values else 0.0,
                "score_range": float(max(normalized_values) - min(normalized_values)) if normalized_values else 0.0,
            })
            
            total_intercept += weighted_sum

        results_df = pd.DataFrame(all_results)
        # Add the final constant term (Hayashi's Constant)
        results_df = pd.concat([results_df, pd.DataFrame([{
            'Item': 'SYSTEM',
            'Category': 'Constant Term',
            'Score': total_intercept
        }])], ignore_index=True)
        
        self.context.set_data(f"quant1_{target_col}", results_df)
        metrics = {
            "status": "completed",
            "target": target_col,
            "valid_rows": int(len(clean_df)),
            "dropped_rows": int(len(df) - len(clean_df)),
            "feature_count": int(X_fit.shape[1]),
            "r_squared": float(r2_score(y, y_pred)),
            "mae": float(mean_absolute_error(y, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y, y_pred))),
            "evaluation_note": "training_data",
        }
        metrics["training_metrics"] = {
            "r_squared": metrics["r_squared"],
            "mae": metrics["mae"],
            "rmse": metrics["rmse"],
        }
        metrics["test_metrics"] = self._regression_train_test_metrics(X_fit, y, target_col)
        metrics["cv_metrics"] = self._regression_cv_metrics(X_fit, y, target_col)
        self.context.set_artifact(f"quant1_{target_col}_metrics", metrics)
        self.context.set_artifact(f"quant1_{target_col}_diagnostics", {
            "spec": quantification_type_1_spec(),
            "items": diagnostics,
        })
        if len(clean_df) < 10:
            self.context.add_warning(f"Type I target '{target_col}' has a small sample size: {len(clean_df)} rows.")
        if X_fit.shape[1] >= len(clean_df):
            self.context.add_warning(
                f"Type I target '{target_col}' may overfit: feature count is close to sample size."
            )
        self.log(f"Type I complete. R-squared: {metrics['r_squared']:.4f}")
        return results_df

    def run_type_2(self, input_key: str, target_col: str, feature_cols: list):
        """
        Quantification Method Type II: Classification.
        This modern implementation uses Logistic Regression to provide similar 
        discriminant scores as Hayashi's original method.
        """
        from sklearn.linear_model import LogisticRegression
        
        df = self.context.get_data(input_key)
        if df is None:
            self.context.add_warning(f"Type II skipped: dataframe '{input_key}' was not found.")
            return
        
        self.log(f"Running Quantification Method Type II (Logistic Regression) on {target_col}")
        clean_df = self._prepare_model_frame(df, target_col, feature_cols, "Type II")
        if clean_df is None:
            return

        class_counts = clean_df[target_col].value_counts()
        if len(class_counts) < 2:
            self._skip("quant2", target_col, "Type II requires at least 2 classes.")
            return
        if len(clean_df) <= len(class_counts):
            self._skip("quant2", target_col, "Type II requires more valid rows than classes.")
            return
        
        X = pd.get_dummies(clean_df[feature_cols], drop_first=True)
        y = clean_df[target_col]
        if X.shape[1] == 0:
            self._skip("quant2", target_col, "Type II has no usable dummy features.")
            return
        
        # Removed multi_class='auto' for compatibility with newer sklearn
        model = LogisticRegression(max_iter=1000)
        model.fit(X, y)
        y_pred = model.predict(X)
        
        # Capture scores for each class
        if len(model.classes_) <= 2:
            # Binary case
            results = pd.DataFrame(model.coef_.T, columns=[str(model.classes_[1])], index=X.columns)
        else:
            # Multi-class case
            results = pd.DataFrame(model.coef_.T, columns=[str(value) for value in model.classes_], index=X.columns)
        
        self.context.set_data(f"quant2_{target_col}", results)
        average = "weighted"
        labels = list(model.classes_)
        metrics = {
            "status": "completed",
            "target": target_col,
            "valid_rows": int(len(clean_df)),
            "dropped_rows": int(len(df) - len(clean_df)),
            "feature_count": int(X.shape[1]),
            "class_distribution": {str(label): int(count) for label, count in class_counts.items()},
            "accuracy": float(accuracy_score(y, y_pred)),
            "precision": float(precision_score(y, y_pred, average=average, zero_division=0)),
            "recall": float(recall_score(y, y_pred, average=average, zero_division=0)),
            "f1": float(f1_score(y, y_pred, average=average, zero_division=0)),
            "confusion_matrix": confusion_matrix(y, y_pred, labels=labels).tolist(),
            "confusion_matrix_labels": [str(label) for label in labels],
            "evaluation_note": "training_data",
        }
        metrics["training_metrics"] = {
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "confusion_matrix": metrics["confusion_matrix"],
            "confusion_matrix_labels": metrics["confusion_matrix_labels"],
        }
        metrics["test_metrics"] = self._classification_train_test_metrics(X, y, target_col)
        metrics["cv_metrics"] = self._classification_cv_metrics(X, y, target_col)
        self.context.set_artifact(f"quant2_{target_col}_metrics", metrics)
        self.context.set_artifact(f"quant2_{target_col}_diagnostics", {
            "spec": quantification_type_2_spec(),
            "class_count": int(len(class_counts)),
            "classes": [str(value) for value in class_counts.index],
        })
        if len(clean_df) < 10:
            self.context.add_warning(f"Type II target '{target_col}' has a small sample size: {len(clean_df)} rows.")
        min_class_ratio = class_counts.min() / class_counts.sum()
        if min_class_ratio < 0.2:
            self.context.add_warning(f"Type II target '{target_col}' has an imbalanced class distribution.")
        self.log("Type II complete.")
        return results

    def _prepare_model_frame(self, df: pd.DataFrame, target_col: str, feature_cols: list, label: str):
        required_cols = [target_col] + list(feature_cols)
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            self.context.add_warning(f"{label} skipped: missing columns: {missing_cols}")
            return None

        for col in feature_cols:
            unique_count = int(df[col].nunique(dropna=True))
            if unique_count > self.high_cardinality_threshold:
                self.context.add_warning(
                    f"{label} feature '{col}' has high cardinality: {unique_count} categories."
                )

        clean_df = df[required_cols].dropna().copy()
        dropped_rows = len(df) - len(clean_df)
        if dropped_rows > 0:
            self.context.add_warning(f"{label} dropped {dropped_rows} rows with missing model values.")

        if clean_df.empty:
            self.context.add_warning(f"{label} skipped: no valid rows after dropping missing values.")
            return None

        return clean_df

    def _skip(self, prefix: str, target_col: str, reason: str):
        self.context.set_artifact(f"{prefix}_{target_col}_metrics", {
            "status": "skipped",
            "target": target_col,
            "reason": reason,
        })
        self.context.add_warning(f"{prefix} for target '{target_col}' skipped: {reason}")

    def _regression_train_test_metrics(self, X: pd.DataFrame, y: pd.Series, target_col: str):
        if not self.enable_train_test_split:
            return {"status": "disabled"}
        if len(X) < 4:
            reason = "train/test split requires at least 4 valid rows for regression."
            self.context.add_warning(f"Type I target '{target_col}' test evaluation skipped: {reason}")
            return {"status": "skipped", "reason": reason}

        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=self.test_size,
                random_state=self.random_state,
            )
            if len(y_test) < 2:
                reason = "test set has fewer than 2 rows; R-squared is not meaningful."
                self.context.add_warning(f"Type I target '{target_col}' test evaluation skipped: {reason}")
                return {"status": "skipped", "reason": reason}
            model = LinearRegression()
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            return {
                "status": "completed",
                "evaluation_method": "train_test_split",
                "test_size": float(self.test_size),
                "random_state": int(self.random_state),
                "train_rows": int(len(y_train)),
                "test_rows": int(len(y_test)),
                "r_squared": float(r2_score(y_test, y_pred)),
                "mae": float(mean_absolute_error(y_test, y_pred)),
                "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            }
        except Exception as exc:
            reason = str(exc)
            self.context.add_warning(f"Type I target '{target_col}' test evaluation failed: {reason}")
            return {"status": "failed", "reason": reason}

    def _regression_cv_metrics(self, X: pd.DataFrame, y: pd.Series, target_col: str):
        if not self.enable_cross_validation:
            return {"status": "disabled"}
        folds = min(int(self.cv_folds), len(X))
        if folds < 2 or len(X) < folds * 2:
            reason = "cross-validation requires enough rows to leave at least 2 rows per fold on average."
            self.context.add_warning(f"Type I target '{target_col}' cross-validation skipped: {reason}")
            return {"status": "skipped", "reason": reason}

        try:
            cv = KFold(n_splits=folds, shuffle=True, random_state=self.random_state)
            scores = cross_validate(
                LinearRegression(),
                X,
                y,
                cv=cv,
                scoring={
                    "r2": "r2",
                    "mae": "neg_mean_absolute_error",
                    "rmse": "neg_root_mean_squared_error",
                },
            )
            return {
                "status": "completed",
                "evaluation_method": "k_fold_cross_validation",
                "cv_folds": int(folds),
                "r_squared_mean": float(np.mean(scores["test_r2"])),
                "r_squared_std": float(np.std(scores["test_r2"])),
                "mae_mean": float(-np.mean(scores["test_mae"])),
                "mae_std": float(np.std(-scores["test_mae"])),
                "rmse_mean": float(-np.mean(scores["test_rmse"])),
                "rmse_std": float(np.std(-scores["test_rmse"])),
            }
        except Exception as exc:
            reason = str(exc)
            self.context.add_warning(f"Type I target '{target_col}' cross-validation failed: {reason}")
            return {"status": "failed", "reason": reason}

    def _classification_train_test_metrics(self, X: pd.DataFrame, y: pd.Series, target_col: str):
        if not self.enable_train_test_split:
            return {"status": "disabled"}
        class_counts = y.value_counts()
        if len(X) < 4 or class_counts.min() < 2:
            reason = "stratified train/test split requires at least 2 rows per class."
            self.context.add_warning(f"Type II target '{target_col}' test evaluation skipped: {reason}")
            return {"status": "skipped", "reason": reason}
        expected_test_rows = math.ceil(len(X) * self.test_size) if isinstance(self.test_size, float) else int(self.test_size)
        if expected_test_rows < y.nunique():
            reason = "test set would have fewer rows than classes."
            self.context.add_warning(f"Type II target '{target_col}' test evaluation skipped: {reason}")
            return {"status": "skipped", "reason": reason}

        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=self.test_size,
                random_state=self.random_state,
                stratify=y,
            )
            if y_train.nunique() < 2 or y_test.nunique() < 2:
                reason = "split result does not contain at least 2 classes in both train and test sets."
                self.context.add_warning(f"Type II target '{target_col}' test evaluation skipped: {reason}")
                return {"status": "skipped", "reason": reason}
            from sklearn.linear_model import LogisticRegression
            model = LogisticRegression(max_iter=1000)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            labels = list(model.classes_)
            return {
                "status": "completed",
                "evaluation_method": "stratified_train_test_split",
                "test_size": float(self.test_size),
                "random_state": int(self.random_state),
                "train_rows": int(len(y_train)),
                "test_rows": int(len(y_test)),
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "precision": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
                "recall": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
                "f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
                "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels).tolist(),
                "confusion_matrix_labels": [str(label) for label in labels],
            }
        except Exception as exc:
            reason = str(exc)
            self.context.add_warning(f"Type II target '{target_col}' test evaluation failed: {reason}")
            return {"status": "failed", "reason": reason}

    def _classification_cv_metrics(self, X: pd.DataFrame, y: pd.Series, target_col: str):
        if not self.enable_cross_validation:
            return {"status": "disabled"}
        class_counts = y.value_counts()
        folds = min(int(self.cv_folds), int(class_counts.min()))
        if folds < 2:
            reason = "stratified cross-validation requires at least 2 rows per class."
            self.context.add_warning(f"Type II target '{target_col}' cross-validation skipped: {reason}")
            return {"status": "skipped", "reason": reason}

        try:
            from sklearn.linear_model import LogisticRegression
            cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=self.random_state)
            scores = cross_validate(
                LogisticRegression(max_iter=1000),
                X,
                y,
                cv=cv,
                scoring={
                    "accuracy": "accuracy",
                    "precision": make_scorer(precision_score, average="weighted", zero_division=0),
                    "recall": make_scorer(recall_score, average="weighted", zero_division=0),
                    "f1": make_scorer(f1_score, average="weighted", zero_division=0),
                },
            )
            return {
                "status": "completed",
                "evaluation_method": "stratified_k_fold_cross_validation",
                "cv_folds": int(folds),
                "accuracy_mean": float(np.mean(scores["test_accuracy"])),
                "accuracy_std": float(np.std(scores["test_accuracy"])),
                "precision_mean": float(np.mean(scores["test_precision"])),
                "precision_std": float(np.std(scores["test_precision"])),
                "recall_mean": float(np.mean(scores["test_recall"])),
                "recall_std": float(np.std(scores["test_recall"])),
                "f1_mean": float(np.mean(scores["test_f1"])),
                "f1_std": float(np.std(scores["test_f1"])),
            }
        except Exception as exc:
            reason = str(exc)
            self.context.add_warning(f"Type II target '{target_col}' cross-validation failed: {reason}")
            return {"status": "failed", "reason": reason}
