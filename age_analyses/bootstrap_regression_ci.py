#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Bootstrap confidence intervals for RMSE, MAE, and Pearson correlation.

Created in November 2024

@author: D M Anisuzzaman
@reviewer: Zachi Attia
Added comments and error handling using GPT4o
"""

import pandas as pd
import numpy as np
from scipy.stats import pearsonr
import logging

logging.basicConfig(level=logging.INFO)

class BootstrapCI:
    def __init__(self, y_org, y_pred, n_iterations=10000, seed=None, confidence_level=95):
        """
        Initialize the BootstrapCI class.

        Parameters:
            y_org (array-like): Ground truth values.
            y_pred (array-like): Predicted values.
            n_iterations (int): Number of bootstrap samples to generate.
            seed (int, optional): Random seed for reproducibility.
            confidence_level (float): Confidence level for intervals.

        Raises:
            ValueError: If confidence_level is not between 0 and 100.
            ValueError: If y_org and y_pred have different lengths.
            TypeError: If y_org or y_pred are not numeric.
            ValueError: If y_org or y_pred contain NaN values.
        """
        if not (0 < confidence_level < 100):
            raise ValueError("confidence_level must be between 0 and 100.")
        if len(y_org) != len(y_pred):
            raise ValueError("y_org and y_pred must have the same length.")

        self.y_org = np.asarray(y_org).flatten()
        self.y_pred = np.asarray(y_pred).flatten()

        if not np.issubdtype(self.y_org.dtype, np.number) or not np.issubdtype(self.y_pred.dtype, np.number):
            raise TypeError("y_org and y_pred must be numeric.")
        if np.isnan(self.y_org).any() or np.isnan(self.y_pred).any():
            raise ValueError("y_org and y_pred must not contain NaN values.")

        self.n_iterations = n_iterations
        self.seed = seed
        self.confidence_level = confidence_level

        # Store bootstrap results
        self.rmse_values = np.empty(self.n_iterations)
        self.mae_values = np.empty(self.n_iterations)
        self.pearson_values = np.empty(self.n_iterations)

        # Random number generator
        self.rng = np.random.default_rng(self.seed)

    @staticmethod
    def calculate_rmse(y_true, y_pred):
        """Calculate RMSE between true and predicted values."""
        return np.sqrt(np.mean((y_true - y_pred) ** 2))

    @staticmethod
    def calculate_mae(y_true, y_pred):
        """Calculate MAE between true and predicted values."""
        return np.mean(np.abs(y_true - y_pred))

    @staticmethod
    def calculate_pearson(y_true, y_pred):
        """Calculate Pearson correlation coefficient between true and predicted values."""
        try:
            return pearsonr(y_true, y_pred)[0]
        except (ValueError, RuntimeError):
            return np.nan

    def run_bootstrap(self):
        """Run the bootstrap sampling to compute RMSE, MAE, and Pearson correlation values."""
        for i in range(self.n_iterations):
            sample_indices = self.rng.choice(len(self.y_org), len(self.y_org), replace=True)
            y_org_sample = self.y_org[sample_indices]
            y_pred_sample = self.y_pred[sample_indices]

            self.rmse_values[i] = self.calculate_rmse(y_org_sample, y_pred_sample)
            self.mae_values[i] = self.calculate_mae(y_org_sample, y_pred_sample)
            self.pearson_values[i] = self.calculate_pearson(y_org_sample, y_pred_sample)

    def calculate_confidence_intervals(self):
        """
        Calculate confidence intervals for RMSE, MAE, and Pearson correlation.

        Returns:
            dict: Dictionary containing confidence intervals.

        Raises:
            ValueError: If bootstrap sampling has not been run.
        """
        if not hasattr(self, 'rmse_values') or not hasattr(self, 'mae_values') or not hasattr(self, 'pearson_values'):
            raise ValueError("Bootstrap sampling has not been run. Call run_bootstrap() first.")

        lower_bound = (100 - self.confidence_level) / 2
        upper_bound = 100 - lower_bound

        rmse_ci = (np.percentile(self.rmse_values, lower_bound), np.percentile(self.rmse_values, upper_bound))
        mae_ci = (np.percentile(self.mae_values, lower_bound), np.percentile(self.mae_values, upper_bound))

        if np.isnan(self.pearson_values).all():
            pearson_ci = (np.nan, np.nan)
            logging.warning("All Pearson correlation calculations resulted in NaN.")
        else:
            pearson_ci = (
                np.nanpercentile(self.pearson_values, lower_bound),
                np.nanpercentile(self.pearson_values, upper_bound)
            )

        return {
            "rmse_ci": rmse_ci,
            "mae_ci": mae_ci,
            "pearson_ci": pearson_ci
        }

    def get_confidence_intervals(self, display=True):
        """
        Calculate confidence intervals and optionally display them.

        Parameters:
            display (bool): If True, prints the confidence intervals.

        Returns:
            dict: Dictionary containing confidence intervals.
        """
        ci = self.calculate_confidence_intervals()

        if display:
            logging.info(f"{self.confidence_level}% Confidence Interval for RMSE: [{ci['rmse_ci'][0]:.4f}, {ci['rmse_ci'][1]:.4f}]")
            logging.info(f"{self.confidence_level}% Confidence Interval for MAE: [{ci['mae_ci'][0]:.4f}, {ci['mae_ci'][1]:.4f}]")
            logging.info(f"{self.confidence_level}% Confidence Interval for Pearson Correlation: [{ci['pearson_ci'][0]:.4f}, {ci['pearson_ci'][1]:.4f}]")

        return ci

# Usage example (not called by the notebooks -- illustrative only):
if __name__ == "__main__":
    try:
        # Replace with a local CSV containing y_org / y_pred columns.
        df = pd.read_csv('path/to/your_predictions.csv')
        y_org = df['y_org']
        y_pred = df['y_pred']

        bootstrap_ci = BootstrapCI(y_org, y_pred, n_iterations=10000, seed=100, confidence_level=95)
        bootstrap_ci.run_bootstrap()
        CI = bootstrap_ci.get_confidence_intervals()
    except Exception as e:
        logging.error(f"An error occurred: {e}")
