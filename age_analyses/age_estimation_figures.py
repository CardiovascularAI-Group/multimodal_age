#!/usr/bin/env python
# coding: utf-8

# ## Load and prepare data

# In[ ]:


import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

import config
from bootstrap_regression_ci import *
from delong_auc_ci import *


# In[ ]:


df_TVT_angio = pd.read_csv(config.data_path("Multimodal_Age", "Cath_Results", "df_FullDataset_wProcedures.csv"))
df_test_all3 = pd.read_csv(config.data_path("Multimodal_Age", "Modality_Comparison", "df_all3_Mortality_AllVariables.csv"))

no_device = df_test_all3["PriorDeviceFlag"].astype(str) == "False"
no_prosthesis = df_test_all3["PriorProsthesisFlag"].astype(str) == "False"
no_cabg = df_test_all3["PriorCABGFlag"].astype(str) == "False"
df_test_all3_woProcedures = df_test_all3[no_device & no_prosthesis & no_cabg].copy()


# In[ ]:


age_est_singleframe = pd.read_csv(config.data_path("Multimodal_Age", "Cath_Results", "res152_50epochs_singleFrame_float_age", "ttv_records_age_regression_singleFrame_2DCNN.csv"))
age_est_multiframe = pd.read_csv(config.data_path("Multimodal_Age", "Cath_Results", "res152_50epochs_multiframe_float_age", "ttv_records_age_regression_multiFrames_2DCNN.csv"))
age_est_video = pd.read_csv(config.data_path("Multimodal_Age", "Cath_Results", "res152_50epochs_video_float_age", "ttv_records_age_regression.csv"))


# In[ ]:


def prepare_age_df(df, patient_col='PatientID', videoname_col='VideoName'):
    out = df.copy()

    # Example assumptions:
    # - PatientID == MRN
    # - Study date can be extracted from VideoName
    out['MRN'] = out[patient_col]

    # adjust this extraction to match your naming format
    # example: grabs YYYYMMDD anywhere in VideoName
    out['StudyDate'] = pd.to_datetime(
        out[videoname_col].str[-8:],
        format='%Y%m%d',
        errors='coerce'
    ).dt.normalize()

    return out


age_est_singleframe_prepped = prepare_age_df(age_est_singleframe)
age_est_multiframe_prepped = prepare_age_df(age_est_multiframe)
age_est_video_prepped = prepare_age_df(age_est_video)


def summarize_ai_age(df, mrn_col='MRN', studydate_col='StudyDate', output_col='output1', new_col='ai_age'):
    """
    Average output_col across all rows/videos for each MRN + StudyDate.
    Returns a dataframe with columns [MRN, StudyDate, new_col].
    """
    out = df.copy()

    # standardize study date so merge is reliable
    out[studydate_col] = pd.to_datetime(out[studydate_col]).dt.normalize()

    out = (
        out.groupby([mrn_col, studydate_col], as_index=False)[output_col]
           .mean()
           .rename(columns={output_col: new_col})
    )
    return out


single_avg = summarize_ai_age(
    age_est_singleframe_prepped,
    mrn_col='MRN',
    studydate_col='StudyDate',
    output_col='output1',
    new_col='estimated_age_singleframe'
)

multi_avg = summarize_ai_age(
    age_est_multiframe_prepped,
    mrn_col='MRN',
    studydate_col='StudyDate',
    output_col='output1',
    new_col='estimated_age_multiframe'
)

video_avg = summarize_ai_age(
    age_est_video_prepped,
    mrn_col='MRN',
    studydate_col='StudyDate',
    output_col='output1',
    new_col='estimated_age_video'
)

df_TVT_angio = df_TVT_angio.copy()

# MRN
df_TVT_angio['MRN'] = df_TVT_angio['MRN'].astype(str)
single_avg['MRN'] = single_avg['MRN'].astype(str)
multi_avg['MRN'] = multi_avg['MRN'].astype(str)
video_avg['MRN'] = video_avg['MRN'].astype(str)

# StudyDate
df_TVT_angio['StudyDate'] = pd.to_datetime(df_TVT_angio['StudyDate']).dt.date
single_avg['StudyDate'] = pd.to_datetime(single_avg['StudyDate']).dt.date
multi_avg['StudyDate'] = pd.to_datetime(multi_avg['StudyDate']).dt.date
video_avg['StudyDate'] = pd.to_datetime(video_avg['StudyDate']).dt.date

df_TVT_angio_merged = (
    df_TVT_angio
    .merge(single_avg, on=['MRN', 'StudyDate'], how='left')
    .merge(multi_avg,  on=['MRN', 'StudyDate'], how='left')
    .merge(video_avg,  on=['MRN', 'StudyDate'], how='left')
)


# ## Angiogram age scatterplots

# In[ ]:


import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error

models = {
  "Single Frame": "estimated_age_singleframe",
  "Multi Frame": "estimated_age_multiframe",
  "Video": "estimated_age_video"
}

df_test = df_TVT_angio_merged[df_TVT_angio_merged["Split"] == "test"].copy()

# ---------------------------------------------------
# Global scatter axis limits across all models
# ---------------------------------------------------
all_true = []
all_pred = []

for col in models.values():
  tmp = df_test[[col, "Age"]].dropna()
  all_true.extend(tmp["Age"].values)
  all_pred.extend(tmp[col].values)

all_true = np.array(all_true)
all_pred = np.array(all_pred)

scatter_min = min(all_true.min(), all_pred.min())
scatter_max = max(all_true.max(), all_pred.max())
scatter_pad = 1.5
scatter_xlim = (scatter_min - scatter_pad, scatter_max + scatter_pad)
scatter_ylim = (scatter_min - scatter_pad, scatter_max + scatter_pad)

# ---------------------------------------------------
# Global Bland–Altman axis limits across all models
# ---------------------------------------------------
all_means = []
all_diffs = []
loa_vals = []

for col in models.values():
  tmp = df_test[[col, "Age"]].dropna()

  x = tmp["Age"].values
  y = tmp[col].values

  mean_vals = (x + y) / 2
  diff_vals = y - x   # predicted - chronological

  bias = np.mean(diff_vals)
  sd = np.std(diff_vals, ddof=1)

  loa_upper = bias + 1.96 * sd
  loa_lower = bias - 1.96 * sd

  all_means.extend(mean_vals)
  all_diffs.extend(diff_vals)
  loa_vals.extend([loa_upper, loa_lower])

all_means = np.array(all_means)
all_diffs = np.array(all_diffs)
loa_vals = np.array(loa_vals)

ba_xmin = all_means.min()
ba_xmax = all_means.max()
ba_xpad = 1.5
ba_xlim = (ba_xmin - ba_xpad, ba_xmax + ba_xpad)

ba_ymin = min(all_diffs.min(), loa_vals.min())
ba_ymax = max(all_diffs.max(), loa_vals.max())
ba_ypad = 1.5
ba_ylim = (ba_ymin - ba_ypad, ba_ymax + ba_ypad)

# ---------------------------------------------------
# Plot
# ---------------------------------------------------
fig, axes = plt.subplots(3, 2, figsize=(14, 18))

for row_idx, (title, col) in enumerate(models.items()):

  tmp = df_test[[col, "Age"]].dropna()

  x = tmp["Age"].values
  y = tmp[col].values
  n = len(tmp)

  rmse = np.sqrt(mean_squared_error(x, y))
  mae = np.mean(np.abs(x - y))
  r = pearsonr(x, y)[0]

  boot = BootstrapCI(
	  y_org=x,
	  y_pred=y,
	  n_iterations=10000,
	  seed=42,
	  confidence_level=95
  )
  boot.run_bootstrap()
  ci = boot.get_confidence_intervals(display=False)

  rmse_ci = ci["rmse_ci"]
  mae_ci = ci["mae_ci"]
  r_ci = ci["pearson_ci"]

  # -----------------------------
  # Scatter plot
  # -----------------------------
  ax_scatter = axes[row_idx, 0]

  ax_scatter.scatter(x, y, alpha=0.18, s=12)

  ax_scatter.plot(
	  [scatter_xlim[0], scatter_xlim[1]],
	  [scatter_ylim[0], scatter_ylim[1]],
	  linestyle="--",
	  linewidth=1
  )

  ax_scatter.set_xlim(scatter_xlim)
  ax_scatter.set_ylim(scatter_ylim)
  ax_scatter.set_aspect("equal", adjustable="box")

  metric_text = (
	  f"N = {n}\n"
	  f"RMSE = {rmse:.2f} [{rmse_ci[0]:.2f}, {rmse_ci[1]:.2f}]\n"
	  f"MAE = {mae:.2f} [{mae_ci[0]:.2f}, {mae_ci[1]:.2f}]\n"
	  f"r = {r:.3f} [{r_ci[0]:.3f}, {r_ci[1]:.3f}]"
  )

  ax_scatter.text(
	  0.05,
	  0.95,
	  metric_text,
	  transform=ax_scatter.transAxes,
	  va="top",
	  bbox=dict(boxstyle="round", facecolor="white", alpha=0.85)
  )

  ax_scatter.set_title(f"{title}: Predicted vs Chronological Age")
  ax_scatter.set_xlabel("Chronological Age")
  ax_scatter.set_ylabel("Predicted Age")

  # -----------------------------
  # Bland–Altman plot
  # -----------------------------
  ax_ba = axes[row_idx, 1]

  mean_vals = (x + y) / 2
  diff_vals = y - x   # predicted - chronological

  bias = np.mean(diff_vals)
  sd_diff = np.std(diff_vals, ddof=1)
  
  loa_upper = bias + 1.96 * sd_diff
  loa_lower = bias - 1.96 * sd_diff
  
  ax_ba.scatter(mean_vals, diff_vals, alpha=0.18, s=12)
  
  ax_ba.axhline(0, linestyle=":", linewidth=1, color="gray")
  ax_ba.axhline(bias, linestyle="-", linewidth=1)
  ax_ba.axhline(loa_upper, linestyle="--", linewidth=1)
  ax_ba.axhline(loa_lower, linestyle="--", linewidth=1)
  
  ax_ba.set_xlim(ba_xlim)
  ax_ba.set_ylim(ba_ylim)
  
  ba_text = (
	  f"Bias = {bias:.2f}\n"
	  f"+1.96 SD = {loa_upper:.2f}\n"
	  f"-1.96 SD = {loa_lower:.2f}"
  )
  
  ax_ba.text(
	  0.05,
	  0.95,
	  ba_text,
	  transform=ax_ba.transAxes,
	  va="top",
	  bbox=dict(boxstyle="round", facecolor="white", alpha=0.85)
  )
  
  ax_ba.set_title(f"{title}: Bland–Altman")
  ax_ba.set_xlabel("Mean Age")
  ax_ba.set_ylabel("Predicted Age − Chronological Age")

plt.tight_layout()
plt.savefig(config.data_path("Multimodal_Age", "Cath_Results", "Age_Scatterplots_BlandAltman.png"), dpi=300, bbox_inches="tight")
plt.show()



# ## AUC at different age cutoffs

# In[ ]:


import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score

cutoffs = [40, 50, 60, 70]

models = {
    "Single Frame": "estimated_age_singleframe",
    "Multi Frame": "estimated_age_multiframe",
    "Video": "estimated_age_video"
}

df_test = df_TVT_angio_merged[df_TVT_angio_merged["Split"] == "test"].copy()

results = []

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, (title, col) in zip(axes, models.items()):

    for cutoff in cutoffs:

        tmp = df_test[[col, "Age"]].dropna().copy()

        y_true = (tmp["Age"] >= cutoff).astype(int)
        y_score = tmp[col]

        # ROC curve
        fpr, tpr, _ = roc_curve(y_true, y_score)

        # AUC + CI using your existing helper
        auc, auc_ci = print_AUC_CI(y_true, y_score)

        legend_text = (
            f"{cutoff} yrs "
            f"(AUC={auc:.3f} [{auc_ci[0]:.3f}, {auc_ci[1]:.3f}])"
        )

        ax.plot(fpr, tpr, label=legend_text, lw=2, alpha=0.8)

        results.append({
            "Model": title,
            "Cutoff": cutoff,
            "N": len(tmp),
            "AUC": round(auc, 3),
            "AUC_CI_low": round(auc_ci[0], 3),
            "AUC_CI_high": round(auc_ci[1], 3),
            "AUC_with_CI": f"{auc:.3f} [{auc_ci[0]:.3f}, {auc_ci[1]:.3f}]"
        })

    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color="gray")

    ax.set_title(title)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig(config.data_path("Multimodal_Age", "Cath_Results", "Age_Cutoff_AUCs.png"), dpi=300, bbox_inches="tight")
plt.show()

# Summary table
auc_results_df = pd.DataFrame(results)
print(auc_results_df)

# Optional pivoted display
auc_pivot = auc_results_df.pivot(index="Cutoff", columns="Model", values="AUC_with_CI")
print("\nAUC summary:")
print(auc_pivot)


# In[ ]:


from sklearn.metrics import roc_curve, confusion_matrix
import pandas as pd
import numpy as np

cutoffs = [40, 50, 60, 70]

models = {
    "singleframe": "estimated_age_singleframe",
    "multiframe": "estimated_age_multiframe",
    "video": "estimated_age_video"
}

df_val = df_TVT_angio_merged[df_TVT_angio_merged["Split"] == "val"].copy()
df_test = df_TVT_angio_merged[df_TVT_angio_merged["Split"] == "test"].copy()

# -----------------------------
# Class prevalence on test set
# -----------------------------
prevalence_map = {}
n_map = {}

for cutoff in cutoffs:
    y_true_all = (df_test["Age"] >= cutoff).astype(int)
    prevalence_map[cutoff] = y_true_all.mean()
    n_map[cutoff] = y_true_all.notna().sum()

# -----------------------------
# Compute thresholds on val and metrics on test
# -----------------------------
results = []

for model_name, col in models.items():

    for cutoff in cutoffs:

        # Validation set: choose threshold using Youden's J
        tmp_val = df_val[[col, "Age"]].dropna().copy()
        y_true_val = (tmp_val["Age"] >= cutoff).astype(int)
        y_score_val = tmp_val[col]

        fpr, tpr, thresholds = roc_curve(y_true_val, y_score_val)
        youden = tpr - fpr
        best_idx = np.argmax(youden)
        best_threshold = thresholds[best_idx]

        # Test set: evaluate AUC, sensitivity, specificity
        tmp_test = df_test[[col, "Age"]].dropna().copy()
        y_true_test = (tmp_test["Age"] >= cutoff).astype(int)
        y_score_test = tmp_test[col]
        y_pred_test = (y_score_test >= best_threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_true_test, y_pred_test, labels=[0, 1]).ravel()

        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan

        auc, auc_ci = print_AUC_CI(y_true_test, y_score_test)

        results.append({
            "cutoff_age": cutoff,
            "model": model_name,
            "AUC": auc,
            "AUC_CI_low": auc_ci[0],
            "AUC_CI_high": auc_ci[1],
            "Sensitivity": sensitivity,
            "Specificity": specificity
        })

results_df = pd.DataFrame(results)

# -----------------------------
# Round and format
# -----------------------------
results_df["AUC"] = results_df["AUC"].round(3)
results_df["AUC_CI_low"] = results_df["AUC_CI_low"].round(3)
results_df["AUC_CI_high"] = results_df["AUC_CI_high"].round(3)
results_df["Sensitivity"] = results_df["Sensitivity"].round(3)
results_df["Specificity"] = results_df["Specificity"].round(3)

results_display = results_df.copy()

results_display["AUC (95% CI)"] = (
    results_display["AUC"].map(lambda x: f"{x:.3f}") +
    " (" +
    results_display["AUC_CI_low"].map(lambda x: f"{x:.3f}") +
    "–" +
    results_display["AUC_CI_high"].map(lambda x: f"{x:.3f}") +
    ")"
)

results_display["Sensitivity"] = results_display["Sensitivity"].map(lambda x: f"{x:.3f}")
results_display["Specificity"] = results_display["Specificity"].map(lambda x: f"{x:.3f}")

# Add prevalence/N once per cutoff
prevalence_df = pd.DataFrame({
    "cutoff_age": cutoffs,
    "N": [n_map[c] for c in cutoffs],
    "Prevalence ≥ cutoff": [f"{prevalence_map[c]*100:.1f}%" for c in cutoffs]
})

# Keep only columns needed for display
results_display = results_display[
    ["cutoff_age", "model", "AUC (95% CI)", "Sensitivity", "Specificity"]
].copy()

# -----------------------------
# Pivot to wide format
# -----------------------------
auc_wide = results_display.pivot_table(
    index="cutoff_age",
    columns="model",
    values="AUC (95% CI)",
    aggfunc="first"
).reset_index()

sens_wide = results_display.pivot_table(
    index="cutoff_age",
    columns="model",
    values="Sensitivity",
    aggfunc="first"
).reset_index()

spec_wide = results_display.pivot_table(
    index="cutoff_age",
    columns="model",
    values="Specificity",
    aggfunc="first"
).reset_index()

# Flatten column names
for df_ in [auc_wide, sens_wide, spec_wide]:
    df_.columns.name = None

auc_wide = auc_wide.rename(columns={
    "singleframe": "Single-frame AUC (95% CI)",
    "multiframe": "Multiframe AUC (95% CI)",
    "video": "Video AUC (95% CI)"
})

sens_wide = sens_wide.rename(columns={
    "singleframe": "Single-frame Sensitivity",
    "multiframe": "Multiframe Sensitivity",
    "video": "Video Sensitivity"
})

spec_wide = spec_wide.rename(columns={
    "singleframe": "Single-frame Specificity",
    "multiframe": "Multiframe Specificity",
    "video": "Video Specificity"
})

# -----------------------------
# Merge final table
# -----------------------------
final_table = prevalence_df.merge(
    auc_wide,
    on="cutoff_age",
    how="left"
).merge(
    sens_wide,
    on="cutoff_age",
    how="left"
).merge(
    spec_wide,
    on="cutoff_age",
    how="left"
)

final_table = final_table.sort_values("cutoff_age").reset_index(drop=True)

final_table_t = final_table.set_index("cutoff_age").T
final_table_t


# ## Sensitivity analyses across demographic and clinical factors

# In[ ]:


import pandas as pd
import numpy as np
from scipy.stats import pearsonr

# -----------------------------
# Models and subgroup columns
# -----------------------------
models = {
    "singleframe": "estimated_age_singleframe",
    "multiframe": "estimated_age_multiframe",
    "video": "estimated_age_video"
}

disease_cols = [
    'Hypertension',
    'Afib',
    'Hyperlipidemia',
    'Congestive heart failure',
    'Myocardial Infarction',
    'Valvular disease',
    'Peripheral vascular disorders',
    'Chronic pulmonary disease',
    'Diabetes',
    'Renal failure',
    'Liver disease'
]

df_test = df_TVT_angio_merged[df_TVT_angio_merged["Split"] == "test"].copy()

# -----------------------------
# Point estimate helpers
# -----------------------------
def calculate_rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

def calculate_mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def calculate_r(y_true, y_pred):
    return pearsonr(y_true, y_pred)[0]

# -----------------------------
# Analysis helper
# -----------------------------
def summarize_subgroup(df, pred_col, subgroup_type, group_label, n_iterations=10000, seed=42):
    tmp = df[["Age", pred_col]].dropna().copy()
    n = len(tmp)

    if n < 3:
        return None

    y_true = tmp["Age"].values
    y_pred = tmp[pred_col].values

    rmse = calculate_rmse(y_true, y_pred)
    mae = calculate_mae(y_true, y_pred)
    r = calculate_r(y_true, y_pred)

    boot = BootstrapCI(
        y_org=y_true,
        y_pred=y_pred,
        n_iterations=n_iterations,
        seed=seed,
        confidence_level=95
    )
    boot.run_bootstrap()
    ci = boot.get_confidence_intervals(display=False)

    return {
        "subgroup_type": subgroup_type,
        "group": group_label,
        "N": n,
        "RMSE": rmse,
        "RMSE_CI_low": ci["rmse_ci"][0],
        "RMSE_CI_high": ci["rmse_ci"][1],
        "MAE": mae,
        "MAE_CI_low": ci["mae_ci"][0],
        "MAE_CI_high": ci["mae_ci"][1],
        "r": r,
        "r_CI_low": ci["pearson_ci"][0],
        "r_CI_high": ci["pearson_ci"][1]
    }

# -----------------------------
# Run analyses
# -----------------------------
results = []

for model_name, pred_col in models.items():

    # Sex
    for group in sorted(df_test["Sex"].dropna().unique()):
        tmp = df_test[df_test["Sex"] == group].copy()
        out = summarize_subgroup(
            df=tmp,
            pred_col=pred_col,
            subgroup_type="Sex",
            group_label=group
        )
        if out is not None:
            out["model"] = model_name
            results.append(out)

    # Race / Ethnicity
    for group in sorted(df_test["combined_race_ethnicity_category"].dropna().unique()):
        tmp = df_test[df_test["combined_race_ethnicity_category"] == group].copy()
        out = summarize_subgroup(
            df=tmp,
            pred_col=pred_col,
            subgroup_type="Race/Ethnicity",
            group_label=group
        )
        if out is not None:
            out["model"] = model_name
            results.append(out)

    # Disease positive / negative
    for disease in disease_cols:
        for label in ["Negative", "Positive"]:
            tmp = df_test[df_test[disease] == label].copy()
            out = summarize_subgroup(
                df=tmp,
                pred_col=pred_col,
                subgroup_type=disease,
                group_label=label
            )
            if out is not None:
                out["model"] = model_name
                results.append(out)

results_df = pd.DataFrame(results)

# -----------------------------
# Optional formatting
# -----------------------------
results_df["RMSE"] = results_df["RMSE"].round(2)
results_df["RMSE_CI_low"] = results_df["RMSE_CI_low"].round(2)
results_df["RMSE_CI_high"] = results_df["RMSE_CI_high"].round(2)

results_df["MAE"] = results_df["MAE"].round(2)
results_df["MAE_CI_low"] = results_df["MAE_CI_low"].round(2)
results_df["MAE_CI_high"] = results_df["MAE_CI_high"].round(2)

results_df["r"] = results_df["r"].round(3)
results_df["r_CI_low"] = results_df["r_CI_low"].round(3)
results_df["r_CI_high"] = results_df["r_CI_high"].round(3)

results_df = results_df.sort_values(
    ["subgroup_type", "group", "model"]
).reset_index(drop=True)


# In[ ]:


# Create formatted metric strings
results_display = results_df.copy()

results_display["RMSE (95% CI)"] = (
    results_display["RMSE"].map(lambda x: f"{x:.2f}") +
    " (" +
    results_display["RMSE_CI_low"].map(lambda x: f"{x:.2f}") +
    "–" +
    results_display["RMSE_CI_high"].map(lambda x: f"{x:.2f}") +
    ")"
)

results_display["MAE (95% CI)"] = (
    results_display["MAE"].map(lambda x: f"{x:.2f}") +
    " (" +
    results_display["MAE_CI_low"].map(lambda x: f"{x:.2f}") +
    "–" +
    results_display["MAE_CI_high"].map(lambda x: f"{x:.2f}") +
    ")"
)

results_display["r (95% CI)"] = (
    results_display["r"].map(lambda x: f"{x:.3f}") +
    " (" +
    results_display["r_CI_low"].map(lambda x: f"{x:.3f}") +
    "–" +
    results_display["r_CI_high"].map(lambda x: f"{x:.3f}") +
    ")"
)

# Keep only columns needed for display
results_display = results_display[
    ["subgroup_type", "group", "model", "N", "RMSE (95% CI)", "MAE (95% CI)", "r (95% CI)"]
].copy()

# Pivot to wide format
rmse_wide = results_display.pivot_table(
    index=["subgroup_type", "group", "N"],
    columns="model",
    values="RMSE (95% CI)",
    aggfunc="first"
).reset_index()

mae_wide = results_display.pivot_table(
    index=["subgroup_type", "group", "N"],
    columns="model",
    values="MAE (95% CI)",
    aggfunc="first"
).reset_index()

r_wide = results_display.pivot_table(
    index=["subgroup_type", "group", "N"],
    columns="model",
    values="r (95% CI)",
    aggfunc="first"
).reset_index()

# Flatten column names
rmse_wide.columns.name = None
mae_wide.columns.name = None
r_wide.columns.name = None

rmse_wide = rmse_wide.rename(columns={
    "singleframe": "Single-frame RMSE (95% CI)",
    "multiframe": "Multiframe RMSE (95% CI)",
    "video": "Video RMSE (95% CI)"
})

mae_wide = mae_wide.rename(columns={
    "singleframe": "Single-frame MAE (95% CI)",
    "multiframe": "Multiframe MAE (95% CI)",
    "video": "Video MAE (95% CI)"
})

r_wide = r_wide.rename(columns={
    "singleframe": "Single-frame r (95% CI)",
    "multiframe": "Multiframe r (95% CI)",
    "video": "Video r (95% CI)"
})

# Merge all tables
final_table = rmse_wide.merge(
    mae_wide,
    on=["subgroup_type", "group", "N"],
    how="outer"
).merge(
    r_wide,
    on=["subgroup_type", "group", "N"],
    how="outer"
)

# Row order: Sex, then Race/Ethnicity, then comorbidities (same relative
# order as the previous alphabetical sort, which happens to start with Afib)
subgroup_order = [
    "Sex",
    "Race/Ethnicity",
    "Afib",
    "Chronic pulmonary disease",
    "Congestive heart failure",
    "Diabetes",
    "Hyperlipidemia",
    "Hypertension",
    "Liver disease",
    "Myocardial Infarction",
    "Peripheral vascular disorders",
    "Renal failure",
    "Valvular disease",
]

final_table["subgroup_type"] = pd.Categorical(
    final_table["subgroup_type"],
    categories=subgroup_order,
    ordered=True
)

final_table = final_table.sort_values(
    ["subgroup_type", "group"]
).reset_index(drop=True)

final_table["subgroup_type"] = final_table["subgroup_type"].astype(str)

# Suppress metrics for subgroups too small to report reliably (e.g. Native
# Hawaiian / Other Pacific Islander); keep the row and its N, blank the metrics.
metric_cols = [
    c for c in final_table.columns
    if c not in ("subgroup_type", "group", "N")
]
final_table.loc[final_table["N"] < 10, metric_cols] = ""

# Choose which model(s) to show -- any subset of "singleframe", "multiframe", "video"
models_to_display = ["multiframe"]

model_display_names = {
    "singleframe": "Single-frame",
    "multiframe": "Multiframe",
    "video": "Video"
}

display_cols = ["subgroup_type", "group", "N"]
for m in models_to_display:
    label = model_display_names[m]
    display_cols += [f"{label} RMSE (95% CI)", f"{label} MAE (95% CI)", f"{label} r (95% CI)"]

final_table = final_table[display_cols]

final_table


# ## Side-by-side scatterplots for age across modalities

# In[ ]:


# Define a function to calculate RMSE
def calculate_rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

# Define a function to calculate MAE
def calculate_mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def plot_side_by_side_scatter(df, x_columns, y_columns, titles, xlabels, ylabels,
                               plot_metrics=None, global_xlim=None, global_ylim=None,
                               save_path=None):
    """
    Parameters:
    - df: DataFrame with columns to plot
    - x_columns, y_columns: list of column names
    - titles, xlabels, ylabels: per-subplot text
    - plot_metrics: dict list (optional) with keys 'r', 'rmse', 'mae' as booleans
    - global_xlim, global_ylim: tuple (min, max) to fix axis limits
    - save_path: path to save PNG
    """

    sns.set(style='white')  # publication-ready background

    num_plots = len(x_columns)
    ncols = 3
    nrows = (num_plots + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows))
    plt.subplots_adjust(wspace=0.05, hspace=0.4)
    axes = axes.flatten()

    for i in range(num_plots):
        ax = axes[i]
        x_col, y_col = x_columns[i], y_columns[i]

        x = df[x_col]
        y = df[y_col]
        valid = x.notna() & y.notna()
        x = x[valid]
        y = y[valid]

        sns.scatterplot(x=x, y=y, ax=ax, color='dodgerblue', alpha=0.7)
        
        # Identity line
        min_val = min(x.min(), y.min())
        max_val = max(x.max(), y.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'k--', lw=1)

        # Metrics
        r_val, _ = pearsonr(x, y)
        rmse = calculate_rmse(x, y)
        mae = calculate_mae(x, y)

        if plot_metrics is None or i >= len(plot_metrics):
            metrics_to_show = {'r': True, 'rmse': True, 'mae': True}
        else:
            metrics_to_show = plot_metrics[i]

        metric_lines = []
        if metrics_to_show.get('r'): metric_lines.append(f"$r$ = {r_val:.3f}")
        if metrics_to_show.get('rmse'): metric_lines.append(f"RMSE = {rmse:.2f}")
        if metrics_to_show.get('mae'): metric_lines.append(f"MAE = {mae:.2f}")

        ax.text(0.05, 0.95, "\n".join(metric_lines), transform=ax.transAxes,
                va='top', fontsize=10, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        # Title and axis labels
        ax.set_title(titles[i], fontsize=12)
        ax.set_xlabel(xlabels[i], fontsize=10)
        ax.set_ylabel(ylabels[i], fontsize=10)
        
        ax.set_aspect('equal')  # Makes the plot square

        # Set axis limits per row
        row_idx = i // ncols
        if isinstance(global_xlim, list) or isinstance(global_xlim, tuple):
            if isinstance(global_xlim[0], (list, tuple)):
                ax.set_xlim(global_xlim[row_idx])
            else:
                ax.set_xlim(global_xlim)
        if isinstance(global_ylim, list) or isinstance(global_ylim, tuple):
            if isinstance(global_ylim[0], (list, tuple)):
                ax.set_ylim(global_ylim[row_idx])
            else:
                ax.set_ylim(global_ylim)

    # Hide any unused subplots
    for j in range(num_plots, len(axes)):
        fig.delaxes(axes[j])

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()
   


# In[ ]:


# Call function to make scatterplots
plot_side_by_side_scatter(
    df_test_all3,
    x_columns=['Cath_Age_on_StudyDate', 'Echo_Age_on_StudyDate', 'ECG_Age_on_StudyDate', 'cath_age_diff', 'cath_age_diff', 'echo_age_diff'],
    y_columns=['cath_est_age', 'echo_est_age', 'ECG_est_age', 'echo_age_diff', 'ECG_age_diff', 'ECG_age_diff'],
    titles=['Age estimation for AI-angiogram model', 'Age estimation for AI-echo model', 'Age estimation for AI-ECG model', 'Age gap for AI-angiogram model\nversus AI-echo model', 'Age gap for AI-angiogram model\nversus AI-ECG model', 'Age gap for  AI-echo model\nversus AI-ECG model'],
    xlabels=['Age on study date', 'Age on study date', 'Age on study date', 'AI-angiogram age gap', 'AI-angiogram age gap', 'AI-echo age gap'],
    ylabels=['AI-angiogram age', 'AI-echo age', 'AI-ECG age', 'AI-echo age gap', 'AI-ECG age gap', 'AI-ECG age gap'],
    plot_metrics=[
        {'r': True, 'rmse': True, 'mae': True},
        {'r': True, 'rmse': True, 'mae': True},
        {'r': True, 'rmse': True, 'mae': True},
        {'r': True, 'rmse': False, 'mae': False},
        {'r': True, 'rmse': False, 'mae': False},
        {'r': True, 'rmse': False, 'mae': False}
    ],
    global_xlim=[(14, 102),(-42,45)],
    global_ylim=[(14, 102),(-42,45)],
    save_path=config.data_path("Multimodal_Age", "Modality_Comparison", "Age_six_panel_scatter_updatedECGavg.png")
)



# ## Patient selection for GRADCAM/saliency-map review
# 
# Selects patients for qualitative saliency-map review, stratified by how far their AI-estimated age falls from their chronological age. Doesn't feed any statistical result in the manuscript -- it only picks which patients get a figure made.
# 

# In[ ]:


# Z-score each modality's age gap so they're on a comparable scale before averaging.
def zscore(s):
    return (s - s.mean()) / s.std()

df_test_all3["cath_age_diff_z"] = zscore(df_test_all3["cath_age_diff"])
df_test_all3["echo_age_diff_z"] = zscore(df_test_all3["echo_age_diff"])
df_test_all3["ECG_age_diff_z"] = zscore(df_test_all3["ECG_age_diff"])


# In[ ]:


gap_cols = ["cath_age_diff_z", "echo_age_diff_z", "ECG_age_diff_z"]

def sample_agegap_review_set(
    df,
    gap_cols,
    id_col="MRN",
    n_each=15,
    near_zero_abs_cutoff=0.25,
    seed=42
):
    """Select n_each patients from each of three age-gap strata (younger than
    chronological age, near zero, older than chronological age), based on the
    mean of the per-modality z-scored age gaps."""
    d = df.copy()

    d = d.dropna(subset=[id_col] + gap_cols).copy()
    d = d.drop_duplicates(subset=[id_col]).copy()

    # Mean signed age gap across modalities
    d["Mean_AgeGap_Normalized"] = d[gap_cols].mean(axis=1)
    d["Abs_Mean_AgeGap_Normalized"] = d["Mean_AgeGap_Normalized"].abs()

    # Define age-gap strata
    d["AgeGap_Group"] = np.select(
        [
            d["Mean_AgeGap_Normalized"] < -near_zero_abs_cutoff,
            d["Mean_AgeGap_Normalized"].abs() <= near_zero_abs_cutoff,
            d["Mean_AgeGap_Normalized"] > near_zero_abs_cutoff
        ],
        [
            "younger_than_chronological",
            "near_zero",
            "older_than_chronological"
        ],
        default=np.nan
    )

    # Check availability
    counts = d["AgeGap_Group"].value_counts(dropna=False)
    print(counts)

    selected = (
        d.dropna(subset=["AgeGap_Group"])
         .groupby("AgeGap_Group", group_keys=False)
         .sample(n=n_each, random_state=seed)
         .copy()
    )

    return selected.sort_values(["AgeGap_Group", "Mean_AgeGap_Normalized"])


# In[ ]:


selected_saliency_review_set = sample_agegap_review_set(
    df_test_all3,
    gap_cols=gap_cols,
    id_col="MRN",
    n_each=15,
    near_zero_abs_cutoff=0.25,
    seed=42
)

selected_saliency_review_set[
    ["MRN", "AgeGap_Group", "Mean_AgeGap_Normalized"] + gap_cols
]

selected_saliency_review_set.to_csv(config.data_path("Multimodal_Age", "Attention_Maps", "RandomAgeGapSaliencyStudies_15perStratum.csv"), index=False)


# In[ ]:




