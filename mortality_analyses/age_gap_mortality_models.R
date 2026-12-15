############################################################
############ Adjusted survival curves and mortality models ##
############################################################
#
# Cox proportional-hazards models relating AI-estimated "age gap" (predicted
# age minus chronological age) to all-cause mortality, for the angiogram
# (cath), echocardiogram, and ECG age-estimation models individually and in
# combination.
#
# Two methodological conventions apply throughout this script:
#   1. Every bimodal/three-modality composite age-gap score is built with
#      standardize_composite() (age_gap_mortality_models_functions.R), which
#      averages the per-modality z-scored gaps and then re-standardizes the
#      composite to mean 0 / SD 1. This keeps every reported "HR per 1-SD"
#      on the same scale regardless of how many modalities were averaged.
#   2. C-index/time-dependent-AUC confidence intervals are computed with the
#      same bootstrap procedure (bootstrap_model_metrics()) everywhere a
#      composite score's discrimination is reported, so results are
#      comparable across tables.

library(survminer)
library(survival)
library(ggplot2)
library(RColorBrewer)
library(gridExtra)
library(dplyr)
library(lubridate)
library(timeROC)
library(broom)
library(stringr)
library(purrr)
library(tibble)
library(tidyr)
library(patchwork)

source("config.R")
source("age_gap_mortality_models_functions.R")


############################################################
## CATH-ONLY ANALYSES: full angiography test cohort
############################################################

df_test_cath <- read.csv(data_path("Multimodal_Age", "Cath_Results", "df_FullCathTest_Mortality_AllVariables.csv"))

df_test_cath_patient <- df_test_cath %>%
  mutate(
    StudyDate_dt = as.Date(StudyDate),
    DeathDate_dt = as.Date(DeathDate),
    LFU_Date_dt = as.Date(LFU_Date_Formatted),
    Dead = as.integer(Dead)
  ) %>%
  arrange(MRN, StudyDate_dt) %>%
  group_by(MRN) %>%
  slice(1) %>% # take earliest if more than one study for an MRN
  ungroup() %>%
  mutate(
    SurvivalEndDate = if_else(Dead == 1, DeathDate_dt, LFU_Date_dt),
    survival_days = as.numeric(SurvivalEndDate - StudyDate_dt),
    survival_years = survival_days / 365.25,
    Charlson = CharlsonIndex,
    PriorDeviceFlag_clean = as.character(PriorDeviceFlag),
    PriorProsthesisFlag_clean = as.character(PriorProsthesisFlag),
    PriorCABGFlag_clean = as.character(PriorCABGFlag),
    ## PriorProcedureDevice: 1 if any of the device/prosthesis/CABG flags is
    ## True, 0 if all three are explicitly False, NA if any is missing.
    PriorProcedureDevice = if_else(
      PriorDeviceFlag_clean == "True" | PriorProsthesisFlag_clean == "True" | PriorCABGFlag_clean == "True",
      1L, 0L,
      missing = NA_integer_
    )
  )

## 1-SD age-gap variable + group (younger/within/older)
df_test_cath_patient <- add_agegap_1sd_vars(df_test_cath_patient, agegap_col = "AngioAgeGap_mean", prefix = "AngioAgeGap")
df_test_cath_patient$AngioAgeGap_group <- factor(
  df_test_cath_patient$AngioAgeGap_group,
  levels = c("AI-age 1+ SD younger", "AI-age within 1 SD", "AI-age 1+ SD older")
)

table(df_test_cath_patient$PriorProcedureDevice, useNA = "ifany")
summary(df_test_cath_patient$Charlson)


## ---------------------------------------------------------------------
## 1-SD-group Cox models + adjusted survival plots (full cohort, subset)
## ---------------------------------------------------------------------

ageadj_cath_full_1SDgroups.cox <- coxph(
  Surv(survival_years, Dead) ~ AngioAgeGap_group + Age + Sex,
  data = df_test_cath_patient
)

cath_full_plot_mf <- model.frame(ageadj_cath_full_1SDgroups.cox)
cath_full_plot_n <- nrow(cath_full_plot_mf)
cath_full_plot_deaths <- sum(cath_full_plot_mf[[1]][, "status"], na.rm = TRUE)

cath_full_1SDgroups_plot <- create_adjusted_plot_single_modality(
  ageadj_cath_full_1SDgroups.cox,
  data = df_test_cath_patient,
  group = "AngioAgeGap_group",
  title = sprintf(
    "**Full testing dataset from<br>angiogram-based age model<br>(*N* = %s; %s deaths)**",
    format(cath_full_plot_n, big.mark = ","),
    format(cath_full_plot_deaths, big.mark = ",")
  ),
  my_colors = my_colors_single_modality,
  age_var = "Age",
  sex_var = "Sex"
)

print(cath_full_1SDgroups_plot)

ggsave(
  data_path("Multimodal_Age", "Modality_Comparison", "SurvivalCurves_AgeAdjusted_CathOnly_1SDgroups_wCI.png"),
  plot = cath_full_1SDgroups_plot$plot, device = "png", height = 8, width = 4
)


## ---------------------------------------------------------------------
## Continuous age-gap model: age/sex-adjusted
## ---------------------------------------------------------------------

ageadj_cath_full_norm.cox <- coxph(
  Surv(survival_years, Dead) ~ AngioAgeGap_1SD + Age + Sex,
  data = df_test_cath_patient
)
summary(ageadj_cath_full_norm.cox)





############################################################
## THREE-MODALITY ANALYSES: angiogram + echo + ECG subset
############################################################

df_test_all3 <- read.csv(data_path("Multimodal_Age", "Modality_Comparison", "df_all3_Mortality_AllVariables.csv"))

df_test_all3 <- df_test_all3 %>%
  mutate(
    StudyDate_dt = as.Date(StudyDate),
    DeathDate_dt = as.Date(DeathDate),
    LFU_Date_dt = as.Date(LFU_Date_Formatted),
    Dead = as.integer(Dead),
    SurvivalEndDate = if_else(Dead == 1, DeathDate_dt, LFU_Date_dt),
    survival_days = as.numeric(SurvivalEndDate - StudyDate_dt),
    survival_years = survival_days / 365.25,
    AngioAgeGap = as.numeric(cath_age_diff),
    EchoAgeGap = as.numeric(echo_age_diff),
    ECGAgeGap = as.numeric(ECG_age_diff),
    MultimodalAgeGap = as.numeric(est_age_avg_3mod) - as.numeric(Cath_Age_on_StudyDate),
    LVEF = as.numeric(LVEF),
    Charlson = CharlsonIndex,
    PriorDeviceFlag_clean = as.character(PriorDeviceFlag),
    PriorProsthesisFlag_clean = as.character(PriorProsthesisFlag),
    PriorCABGFlag_clean = as.character(PriorCABGFlag),
    ## PriorProcedureDevice: 1 if any of the device/prosthesis/CABG flags is
    ## True, 0 if all three are explicitly False, NA if any is missing.
    PriorProcedureDevice = if_else(
      PriorDeviceFlag_clean == "True" | PriorProsthesisFlag_clean == "True" | PriorCABGFlag_clean == "True",
      1L, 0L,
      missing = NA_integer_
    )
  )

table(df_test_all3$PriorProcedureDevice, useNA = "ifany")
summary(df_test_all3$Charlson)
summary(df_test_all3$LVEF)

## Per-modality 1-SD age-gap variables + groups
df_test_all3 <- add_agegap_1sd_vars(df_test_all3, agegap_col = "AngioAgeGap", prefix = "AngioAgeGap")
df_test_all3 <- add_agegap_1sd_vars(df_test_all3, agegap_col = "EchoAgeGap", prefix = "EchoAgeGap")
df_test_all3 <- add_agegap_1sd_vars(df_test_all3, agegap_col = "ECGAgeGap", prefix = "ECGAgeGap")

## Three-modality composite: average of the three per-modality 1-SD gaps,
## re-standardized to mean 0 / SD 1.
df_test_all3$avg_age_gap_1SD <- standardize_composite(
  df_test_all3, c("AngioAgeGap_1SD", "EchoAgeGap_1SD", "ECGAgeGap_1SD")
)

## ---------------------------------------------------------------------
## Per-modality 1SD-group Cox models + combined 3-panel adjusted plot
## ---------------------------------------------------------------------

ageadj_cath_1SDgroups.cox <- coxph(Surv(survival_years, Dead) ~ AngioAgeGap_group + Cath_Age_on_StudyDate + Sex, data = df_test_all3)
ageadj_echo_1SDgroups.cox <- coxph(Surv(survival_years, Dead) ~ EchoAgeGap_group + Echo_Age_on_StudyDate + Sex, data = df_test_all3)
ageadj_ECG_1SDgroups.cox <- coxph(Surv(survival_years, Dead) ~ ECGAgeGap_group + ECG_Age_on_StudyDate + Sex, data = df_test_all3)

cath_plot <- create_adjusted_plot_single_modality(ageadj_cath_1SDgroups.cox, df_test_all3, "AngioAgeGap_group", "Angiogram-based model", my_colors_single_modality, "Cath_Age_on_StudyDate", "Sex")
echo_plot <- create_adjusted_plot_single_modality(ageadj_echo_1SDgroups.cox, df_test_all3, "EchoAgeGap_group", "Echocardiogram-based model", my_colors_single_modality, "Echo_Age_on_StudyDate", "Sex")
ECG_plot <- create_adjusted_plot_single_modality(ageadj_ECG_1SDgroups.cox, df_test_all3, "ECGAgeGap_group", "ECG-based model", my_colors_single_modality, "ECG_Age_on_StudyDate", "Sex")

combined_plot_1SDgroups <- grid.arrange(
  cath_plot$plot, echo_plot$plot, ECG_plot$plot,
  ncol = 3,
  layout_matrix = rbind(c(1, 2, 3), c(1, 2, 3), c(1, 2, 3)),
  heights = c(2, 2, 2), widths = c(15, 15, 15)
)

print(combined_plot_1SDgroups)

ggsave(
  data_path("Multimodal_Age", "Modality_Comparison", "SurvivalCurves_AgeAdjusted_ThreeSeparate_1SDgroups_wCIs.png"),
  plot = combined_plot_1SDgroups, device = "png", height = 8, width = 12
)

## ---------------------------------------------------------------------
## Clinically adjusted multimodal models: three-modality subset and
## no-prior-procedure/device sensitivity subset
## ---------------------------------------------------------------------

ageadj_all3_multimodal.cox <- coxph(Surv(survival_years, Dead) ~ avg_age_gap_1SD + Cath_Age_on_StudyDate + Sex, data = df_test_all3)
summary(ageadj_all3_multimodal.cox)

clinadj_all3_multimodal.cox <- coxph(
  Surv(survival_years, Dead) ~ avg_age_gap_1SD + Cath_Age_on_StudyDate + Sex + Charlson + PriorProcedureDevice + LVEF,
  data = df_test_all3
)
summary(clinadj_all3_multimodal.cox)

df_test_all3_woProcedures <- df_test_all3 %>%
  filter(PriorProcedureDevice == 0)

## Recompute the three-modality composite within this restricted cohort so
## its mean/SD reflect the subset being modeled, matching how the per-modality
## 1-SD variables are handled for the cath-only no-procedure subset above.
df_test_all3_woProcedures$avg_age_gap_1SD <- standardize_composite(
  df_test_all3_woProcedures, c("AngioAgeGap_1SD", "EchoAgeGap_1SD", "ECGAgeGap_1SD")
)

ageadj_all3_multimodal_woProcedures.cox <- coxph(Surv(survival_years, Dead) ~ avg_age_gap_1SD + Cath_Age_on_StudyDate + Sex, data = df_test_all3_woProcedures)
summary(ageadj_all3_multimodal_woProcedures.cox)

## PriorProcedureDevice is omitted here because it is constant by design.
clinadj_all3_multimodal_woProcedures.cox <- coxph(
  Surv(survival_years, Dead) ~ avg_age_gap_1SD + Cath_Age_on_StudyDate + Sex + Charlson + LVEF,
  data = df_test_all3_woProcedures
)
summary(clinadj_all3_multimodal_woProcedures.cox)

extract_multimodal_hr <- function(model, analysis_label, covariates_label) {
  mf <- model.frame(model)
  broom::tidy(model, exponentiate = TRUE, conf.int = TRUE) %>%
    filter(term == "avg_age_gap_1SD") %>%
    transmute(
      Analysis = analysis_label,
      N = nrow(mf),
      Deaths = sum(mf[[1]][, "status"], na.rm = TRUE),
      Covariates = covariates_label,
      HR = estimate, CI_lower = conf.low, CI_upper = conf.high, p_value = p.value
    )
}

all3_multimodal_adjusted_results_table <- bind_rows(
  extract_multimodal_hr(ageadj_all3_multimodal.cox, "Three-modality subset", "Age, sex"),
  extract_multimodal_hr(clinadj_all3_multimodal.cox, "Three-modality subset", "Age, sex, Charlson Comorbidity Index, prior procedure/device, LVEF"),
  extract_multimodal_hr(ageadj_all3_multimodal_woProcedures.cox, "No prior procedure/device subset", "Age, sex"),
  extract_multimodal_hr(clinadj_all3_multimodal_woProcedures.cox, "No prior procedure/device subset", "Age, sex, Charlson Comorbidity Index, LVEF")
) %>%
  mutate(
    HR_CI = sprintf("%.2f (%.2f-%.2f)", HR, CI_lower, CI_upper),
    p_value_fmt = format_p(p_value, threshold = 0.0001, digits = 3)
  ) %>%
  select(Analysis, N, Deaths, Covariates, `HR per 1-SD multimodal age gap` = HR_CI, `p-value` = p_value_fmt)

print(all3_multimodal_adjusted_results_table)

write.csv(
  all3_multimodal_adjusted_results_table,
  data_path("Multimodal_Age", "Modality_Comparison", "All3_Multimodal_AgeGap_Adjusted_Sensitivity_Results.csv"),
  row.names = FALSE
)


############################################################
## MODALITY-COMPARISON: continuous age-gap models, HRs, C-index,
## time-dependent AUC, and LRTs across every modality combination
############################################################

## Bimodal composites, re-standardized the same way as the three-modality
## composite above. The three-modality comparison below reuses
## avg_age_gap_1SD computed above rather than a separate "_all3" column.
df_test_all3$avg_age_gap_1SD_angio_echo <- standardize_composite(df_test_all3, c("AngioAgeGap_1SD", "EchoAgeGap_1SD"))
df_test_all3$avg_age_gap_1SD_angio_ECG <- standardize_composite(df_test_all3, c("AngioAgeGap_1SD", "ECGAgeGap_1SD"))
df_test_all3$avg_age_gap_1SD_echo_ECG <- standardize_composite(df_test_all3, c("EchoAgeGap_1SD", "ECGAgeGap_1SD"))

## Complete-case analysis dataset so every model in the comparison is fit on
## the same patients.
model_compare_vars <- c(
  "survival_years", "Dead", "Cath_Age_on_StudyDate", "Sex",
  "AngioAgeGap_1SD", "EchoAgeGap_1SD", "ECGAgeGap_1SD",
  "avg_age_gap_1SD", "avg_age_gap_1SD_angio_echo", "avg_age_gap_1SD_angio_ECG", "avg_age_gap_1SD_echo_ECG"
)

df_compare <- df_test_all3 %>%
  filter(complete.cases(across(all_of(model_compare_vars))), survival_years >= 0) %>%
  mutate(Dead = as.integer(Dead), Sex = factor(Sex))

cat("Model-comparison N:", nrow(df_compare), "\n")
cat("Model-comparison deaths:", sum(df_compare$Dead == 1, na.rm = TRUE), "\n")

## One coxph fit per named model, reused by the apparent-metrics, bootstrap,
## and paired-bootstrap steps below so every step is fit identically.
fit_model_by_name <- function(data, model_name) {
  rhs <- switch(
    model_name,
    "All Three" = "avg_age_gap_1SD",
    "Angio + Echo" = "avg_age_gap_1SD_angio_echo",
    "Angio + ECG" = "avg_age_gap_1SD_angio_ECG",
    "Echo + ECG" = "avg_age_gap_1SD_echo_ECG",
    "Just Angio" = "AngioAgeGap_1SD",
    "Just Echo" = "EchoAgeGap_1SD",
    "Just ECG" = "ECGAgeGap_1SD",
    stop("Unknown model_name: ", model_name)
  )
  coxph(as.formula(paste0("Surv(survival_years, Dead) ~ ", rhs, " + Cath_Age_on_StudyDate + Sex")), data = data, x = TRUE, y = TRUE)
}

model_names <- c("All Three", "Angio + Echo", "Angio + ECG", "Echo + ECG", "Just Angio", "Just Echo", "Just ECG")
model_terms <- c(
  "All Three" = "avg_age_gap_1SD",
  "Angio + Echo" = "avg_age_gap_1SD_angio_echo",
  "Angio + ECG" = "avg_age_gap_1SD_angio_ECG",
  "Echo + ECG" = "avg_age_gap_1SD_echo_ECG",
  "Just Angio" = "AngioAgeGap_1SD",
  "Just Echo" = "EchoAgeGap_1SD",
  "Just ECG" = "ECGAgeGap_1SD"
)

model_fits <- setNames(lapply(model_names, fit_model_by_name, data = df_compare), model_names)

## ---------------------------------------------------------------------
## HR table and forest plot
## ---------------------------------------------------------------------

model_estimates <- bind_rows(
  lapply(model_names, function(m) cbind(model = m, extract_hr(model_fits[[m]], model_terms[[m]])))
) %>%
  mutate(model = factor(model, levels = model_names))

model_order <- model_names

model_estimates_plot <- model_estimates %>% mutate(model = factor(model, levels = rev(model_order)))

HR_panel <- ggplot(model_estimates_plot, aes(x = model, y = estimate)) +
  geom_pointrange(aes(ymin = lower_CI, ymax = upper_CI), linewidth = 0.8, size = 0.4) +
  geom_hline(yintercept = 1, linetype = "dashed") +
  coord_flip() +
  theme_minimal(base_size = 18) +
  labs(title = "A. Association with mortality", x = NULL, y = "HR per 1-SD higher age gap\n(95% CI)")

## ---------------------------------------------------------------------
## Nested Cox models for likelihood-ratio tests (separate modality terms
## so models are properly nested)
## ---------------------------------------------------------------------

nested_angio_echo.cox <- coxph(Surv(survival_years, Dead) ~ AngioAgeGap_1SD + EchoAgeGap_1SD + Cath_Age_on_StudyDate + Sex, data = df_compare, x = TRUE, y = TRUE)
nested_angio_ECG.cox <- coxph(Surv(survival_years, Dead) ~ AngioAgeGap_1SD + ECGAgeGap_1SD + Cath_Age_on_StudyDate + Sex, data = df_compare, x = TRUE, y = TRUE)
nested_echo_ECG.cox <- coxph(Surv(survival_years, Dead) ~ EchoAgeGap_1SD + ECGAgeGap_1SD + Cath_Age_on_StudyDate + Sex, data = df_compare, x = TRUE, y = TRUE)
nested_all3.cox <- coxph(Surv(survival_years, Dead) ~ AngioAgeGap_1SD + EchoAgeGap_1SD + ECGAgeGap_1SD + Cath_Age_on_StudyDate + Sex, data = df_compare, x = TRUE, y = TRUE)

## AIC/logLik across the three two-modality nested models -- diagnostic only.
## The two-modality model actually used for the LRT and paired-bootstrap
## comparisons below is selected by bootstrap C-index (see "Best two-modality
## model" section), so the same pairing is named and tested everywhere.
two_modality_lrt_table <- data.frame(
  model = c("Angio + Echo", "Angio + ECG", "Echo + ECG"),
  logLik = c(as.numeric(logLik(nested_angio_echo.cox)), as.numeric(logLik(nested_angio_ECG.cox)), as.numeric(logLik(nested_echo_ECG.cox))),
  AIC = c(AIC(nested_angio_echo.cox), AIC(nested_angio_ECG.cox), AIC(nested_echo_ECG.cox))
) %>%
  arrange(AIC)

print(two_modality_lrt_table)

## ---------------------------------------------------------------------
## Apparent (in-sample) C-index and time-dependent AUC per model
## ---------------------------------------------------------------------

apparent_metrics <- bind_rows(
  lapply(model_names, function(m) get_model_metrics(model_fits[[m]], df_compare, m))
)
print(apparent_metrics)

## ---------------------------------------------------------------------
## Bootstrap CIs for C-index and 3-/5-year AUC
## ---------------------------------------------------------------------

## For testing, drop B to 100 first; use B = 1000+ for final manuscript results.
bootstrap_metrics <- bind_rows(
  lapply(model_names, function(m) bootstrap_model_metrics(df_compare, m, fit_model_by_name, B = 1000, times = c(3, 5), seed = 100))
)
print(bootstrap_metrics)

write.csv(
  bootstrap_metrics,
  data_path("Multimodal_Age", "Modality_Comparison", "ModelComparison_Cindex_AUC_bootstrap.csv"),
  row.names = FALSE
)

bootstrap_metrics_plot <- bootstrap_metrics %>% mutate(model = factor(model, levels = rev(model_order)))

Cindex_panel <- ggplot(bootstrap_metrics_plot, aes(x = model, y = C_index)) +
  geom_pointrange(aes(ymin = C_index_lower, ymax = C_index_upper), linewidth = 0.8, size = 0.4) +
  coord_flip() +
  theme_minimal(base_size = 18) +
  labs(title = "B. Survival discrimination", x = NULL, y = "Harrell's C-index\n(bootstrap 95% CI)")

Figure_modality_HR_Cindex <- HR_panel + Cindex_panel + plot_layout(ncol = 2, widths = c(1, 1))
print(Figure_modality_HR_Cindex)

ggsave(
  data_path("Multimodal_Age", "Modality_Comparison", "Figure_ModalityComparison_HR_Cindex.png"),
  plot = Figure_modality_HR_Cindex, width = 14, height = 7, dpi = 300
)

## ---------------------------------------------------------------------
## Best two-modality model (by bootstrap C-index): LRT vs All Three, then
## paired bootstrap comparison vs All Three. Both use the same selected
## pairing, so the model named in the manuscript table matches the model
## the reported LRT/paired-bootstrap statistics were computed for.
## ---------------------------------------------------------------------

best_two_model_name <- bootstrap_metrics %>%
  filter(model %in% c("Angio + Echo", "Angio + ECG", "Echo + ECG")) %>%
  arrange(desc(C_index)) %>%
  slice(1) %>%
  pull(model)

cat("Best two-modality model by bootstrap C-index:", best_two_model_name, "\n")

best_two_nested.cox <- switch(
  best_two_model_name,
  "Angio + Echo" = nested_angio_echo.cox,
  "Angio + ECG" = nested_angio_ECG.cox,
  "Echo + ECG" = nested_echo_ECG.cox
)

lrt_best_two_vs_all3 <- anova(best_two_nested.cox, nested_all3.cox, test = "LRT")
print(lrt_best_two_vs_all3)

paired_comparison_all3_vs_best2 <- paired_bootstrap_compare(
  data = df_compare, model_a = "All Three", model_b = best_two_model_name,
  fit_fn = fit_model_by_name, B = 1000, times = c(3, 5), seed = 200
)
print(paired_comparison_all3_vs_best2)

write.csv(
  paired_comparison_all3_vs_best2,
  data_path("Multimodal_Age", "Modality_Comparison", "ModelComparison_All3_vs_Best2_paired_bootstrap.csv"),
  row.names = FALSE
)

## ---------------------------------------------------------------------
## Manuscript table: modality-comparison metrics
## ---------------------------------------------------------------------

modality_comparison_table <- model_estimates %>%
  left_join(bootstrap_metrics, by = "model") %>%
  mutate(
    model = factor(model, levels = model_order),
    HR_95CI = format_est_ci(estimate, lower_CI, upper_CI, digits = 2),
    Cindex_95CI = format_est_ci(C_index, C_index_lower, C_index_upper, digits = 3),
    AUC3yr_95CI = format_est_ci(AUC_3yr, AUC_3yr_lower, AUC_3yr_upper, digits = 3),
    AUC5yr_95CI = format_est_ci(AUC_5yr, AUC_5yr_lower, AUC_5yr_upper, digits = 3),
    P_value = format_p(p_value, threshold = 0.0001, digits = 4)
  ) %>%
  arrange(model) %>%
  select(
    Model = model,
    `HR per 1-SD age gap (95% CI)` = HR_95CI,
    `P value` = P_value,
    `Harrell C-index (95% CI)` = Cindex_95CI,
    `3-year AUC (95% CI)` = AUC3yr_95CI,
    `5-year AUC (95% CI)` = AUC5yr_95CI
  )

print(modality_comparison_table)

write.csv(
  modality_comparison_table,
  data_path("Multimodal_Age", "Modality_Comparison", "Table_ModalityComparison_HR_Cindex_AUC.csv"),
  row.names = FALSE
)

## ---------------------------------------------------------------------
## Manuscript table: formal comparison of all-three vs best two-modality
## ---------------------------------------------------------------------

lrt_table_raw <- as.data.frame(lrt_best_two_vs_all3)
lrt_chisq <- lrt_table_raw$Chisq[2]
lrt_df <- lrt_table_raw$Df[2]
lrt_p <- lrt_table_raw$`Pr(>|Chi|)`[2]

formal_comparison_table <- paired_comparison_all3_vs_best2 %>%
  mutate(
    best_two_model = gsub("All Three minus ", "", comparison),
    LRT_chisq = lrt_chisq, LRT_df = lrt_df, LRT_p = lrt_p,
    `Delta C-index (95% CI)` = format_est_ci(diff_C_index, diff_C_index_lower, diff_C_index_upper, digits = 3),
    `Delta C-index P` = format_p(diff_C_index_p, threshold = 0.0001, digits = 4),
    `Delta 3-year AUC (95% CI)` = format_est_ci(diff_AUC_3yr, diff_AUC_3yr_lower, diff_AUC_3yr_upper, digits = 3),
    `Delta 3-year AUC P` = format_p(diff_AUC_3yr_p, threshold = 0.0001, digits = 4),
    `Delta 5-year AUC (95% CI)` = format_est_ci(diff_AUC_5yr, diff_AUC_5yr_lower, diff_AUC_5yr_upper, digits = 3),
    `Delta 5-year AUC P` = format_p(diff_AUC_5yr_p, threshold = 0.0001, digits = 4),
    `LRT P` = format_p(LRT_p, threshold = 0.0001, digits = 4)
  ) %>%
  select(
    Comparison = comparison, `Best two-modality model` = best_two_model,
    `LRT chi-square` = LRT_chisq, `LRT df` = LRT_df, `LRT P`,
    `Delta C-index (95% CI)`, `Delta C-index P`,
    `Delta 3-year AUC (95% CI)`, `Delta 3-year AUC P`,
    `Delta 5-year AUC (95% CI)`, `Delta 5-year AUC P`
  )

print(formal_comparison_table)

write.csv(
  formal_comparison_table,
  data_path("Multimodal_Age", "Modality_Comparison", "Table_AllThree_vs_BestTwo_FormalComparison.csv"),
  row.names = FALSE
)


############################################################
## SEX SUBGROUP ANALYSES: multimodal age gap in the three-modality cohort
############################################################

sex_results_table <- bind_rows(
  run_sex_subgroup_model(df_test_all3, "M", "Male"),
  run_sex_subgroup_model(df_test_all3, "F", "Female")
) %>%
  select(Sex, N, Deaths, `HR per 1-SD multimodal age gap`, `p-value`)

print(sex_results_table)

write.csv(
  sex_results_table,
  data_path("Multimodal_Age", "Modality_Comparison", "All3_Multimodal_Sex_Subgroup_Results.csv"),
  row.names = FALSE
)


############################################################
## CLINICAL DISEASE SUBGROUP ANALYSES: multimodal age gap, one row
## per disease-negative and disease-positive subgroup
############################################################

## Uses display names but searches for either space-name or period-name columns.
disease_map <- tibble::tribble(
  ~display_name,                       ~possible_cols,
  "Atrial fibrillation",               c("Afib"),
  "Chronic pulmonary disease",         c("Chronic pulmonary disease", "Chronic.pulmonary.disease"),
  "Congestive heart failure",          c("Congestive heart failure", "Congestive.heart.failure"),
  "Diabetes",                          c("Diabetes"),
  "Hyperlipidemia",                    c("Hyperlipidemia"),
  "Hypertension",                      c("Hypertension"),
  "Liver disease",                     c("Liver disease", "Liver.disease"),
  "Myocardial infarction",             c("Myocardial Infarction", "Myocardial.Infarction"),
  "Peripheral vascular disease",       c("Peripheral vascular disorders", "Peripheral.vascular.disorders"),
  "Renal failure",                     c("Renal failure", "Renal.failure"),
  "Valvular disease",                  c("Valvular disease", "Valvular.disease")
)

find_existing_col <- function(possible_cols, data) {
  found <- possible_cols[possible_cols %in% names(data)]
  if (length(found) == 0) return(NA_character_)
  found[1]
}

disease_map <- disease_map %>%
  rowwise() %>%
  mutate(variable = find_existing_col(possible_cols, df_test_all3)) %>%
  ungroup()

print(disease_map %>% select(display_name, variable))

disease_results_table <- disease_map %>%
  filter(!is.na(variable)) %>%
  mutate(
    results = purrr::map2(display_name, variable, function(disease_name, disease_col) {
      bind_rows(
        run_disease_subgroup_model(df_test_all3, disease_name, disease_col, "Negative"),
        run_disease_subgroup_model(df_test_all3, disease_name, disease_col, "Positive")
      )
    })
  ) %>%
  select(results) %>%
  tidyr::unnest(results)

missing_disease_rows <- disease_map %>%
  filter(is.na(variable)) %>%
  transmute(
    Disease = display_name, `Disease status` = "variable not found",
    N = NA_integer_, Deaths = NA_integer_,
    `HR per 1-SD multimodal age gap` = NA_character_, `p-value` = NA_character_,
    Status = "variable not found"
  )

disease_results_table <- bind_rows(disease_results_table, missing_disease_rows) %>%
  arrange(Disease, factor(`Disease status`, levels = c("Negative", "Positive", "variable not found"))) %>%
  select(Disease, `Disease status`, N, Deaths, `HR per 1-SD multimodal age gap`, `p-value`)

print(disease_results_table, n = Inf)

write.csv(
  disease_results_table,
  data_path("Multimodal_Age", "Modality_Comparison", "All3_Multimodal_Disease_Subgroup_Results.csv"),
  row.names = FALSE
)


############################################################
## EXPLORATORY PHENOTYPE ANALYSES FOR MODEL EXPLAINABILITY
## Angiographic stenosis/lesion complexity and echocardiographic LVEF
############################################################

df_test_cath_patient_explain <- df_test_cath_patient %>%
  mutate(
    PriorCVProcedureDeviceFlag = case_when(
      clean_true_false(PriorDeviceFlag) | clean_true_false(PriorProsthesisFlag) | clean_true_false(PriorCABGFlag) ~ TRUE,
      clean_true_false(PriorDeviceFlag) == FALSE & clean_true_false(PriorProsthesisFlag) == FALSE & clean_true_false(PriorCABGFlag) == FALSE ~ FALSE,
      TRUE ~ NA
    ),
    # NOTE: verify whether "no_lesion_data" means true no lesion vs missing/no
    # structured lesion data. If it means missing data, set it to NA instead.
    stenosis_severity_score = case_when(
      stenosis_category == "no_lesion_data" ~ 0,
      stenosis_category == "< 50%" ~ 1,
      stenosis_category == "50-69%" ~ 2,
      stenosis_category == "70-99%" ~ 3,
      stenosis_category == "100% occluded" ~ 4,
      stenosis_category == "Missing" ~ NA_real_,
      TRUE ~ NA_real_
    ),
    stenosis_category_factor = factor(stenosis_category, levels = c("no_lesion_data", "< 50%", "50-69%", "70-99%", "100% occluded")),
    any_lesion_complexity_feature_clean = clean_true_false(any_lesion_complexity_feature)
  )

table(df_test_cath_patient_explain$stenosis_category, useNA = "ifany")
table(df_test_cath_patient_explain$stenosis_severity_score, useNA = "ifany")
table(df_test_cath_patient_explain$any_lesion_complexity_feature_clean, useNA = "ifany")
table(df_test_cath_patient_explain$PriorCVProcedureDeviceFlag, useNA = "ifany")

angio_explain_age_sex.lm <- lm(AngioAgeGap_1SD ~ stenosis_severity_score + any_lesion_complexity_feature_clean + Age + Sex, data = df_test_cath_patient_explain)
summary(angio_explain_age_sex.lm)

angio_explain_clinadj.lm <- lm(
  AngioAgeGap_1SD ~ stenosis_severity_score + any_lesion_complexity_feature_clean + Age + Sex + CharlsonIndex + PriorCVProcedureDeviceFlag,
  data = df_test_cath_patient_explain
)
summary(angio_explain_clinadj.lm)

## Categorical stenosis model -- a sensitivity check on the linear-trend
## assumption behind the continuous stenosis_severity_score term used in
## explainability_results_table below: refits the same association with
## stenosis modeled as a category rather than a 0-4 linear score, to check
## whether the linear encoding masks a non-linear per-category effect.
## Produces its own standalone results table below, separate from
## explainability_results_table.
angio_explain_stenosis_categorical.lm <- lm(
  AngioAgeGap_1SD ~ stenosis_category_factor + any_lesion_complexity_feature_clean + Age + Sex + CharlsonIndex + PriorCVProcedureDeviceFlag,
  data = df_test_cath_patient_explain
)
summary(angio_explain_stenosis_categorical.lm)

df_test_all3_explain <- df_test_all3 %>%
  mutate(
    PriorCVProcedureDeviceFlag = case_when(
      clean_true_false(PriorDeviceFlag) | clean_true_false(PriorProsthesisFlag) | clean_true_false(PriorCABGFlag) ~ TRUE,
      clean_true_false(PriorDeviceFlag) == FALSE & clean_true_false(PriorProsthesisFlag) == FALSE & clean_true_false(PriorCABGFlag) == FALSE ~ FALSE,
      TRUE ~ NA
    )
  )

summary(df_test_all3_explain$LVEF)
table(df_test_all3_explain$PriorCVProcedureDeviceFlag, useNA = "ifany")

echo_explain_age_sex.lm <- lm(EchoAgeGap_1SD ~ LVEF + Echo_Age_on_StudyDate + Sex, data = df_test_all3_explain)
summary(echo_explain_age_sex.lm)

echo_explain_clinadj.lm <- lm(EchoAgeGap_1SD ~ LVEF + Echo_Age_on_StudyDate + Sex + CharlsonIndex + PriorCVProcedureDeviceFlag, data = df_test_all3_explain)
summary(echo_explain_clinadj.lm)

explainability_results_table <- bind_rows(
  extract_lm_terms(angio_explain_age_sex.lm, "Angiography cohort: age and sex adjusted", "Angiogram age gap", c("stenosis_severity_score", "any_lesion_complexity_feature_cleanTRUE")),
  extract_lm_terms(angio_explain_clinadj.lm, "Angiography cohort: clinically adjusted", "Angiogram age gap", c("stenosis_severity_score", "any_lesion_complexity_feature_cleanTRUE")),
  extract_lm_terms(echo_explain_age_sex.lm, "Three-modality cohort: age and sex adjusted", "Echo age gap", c("LVEF")),
  extract_lm_terms(echo_explain_clinadj.lm, "Three-modality cohort: clinically adjusted", "Echo age gap", c("LVEF"))
) %>%
  mutate(
    Predictor = case_when(
      Term == "stenosis_severity_score" ~ "Maximum stenosis severity",
      Term == "any_lesion_complexity_feature_cleanTRUE" ~ "Any lesion-complexity feature",
      Term == "LVEF" ~ "LVEF",
      TRUE ~ Term
    ),
    `Beta (95% CI)` = sprintf("%.3f (%.3f to %.3f)", Beta, CI_lower, CI_upper),
    `p-value` = format_p(p_value)
  ) %>%
  select(Analysis, Outcome, N, Predictor, `Beta (95% CI)`, `p-value`)

print(explainability_results_table)

write.csv(
  explainability_results_table,
  data_path("Multimodal_Age", "Modality_Comparison", "Explainability_Phenotype_Association_Results.csv"),
  row.names = FALSE
)

## Per-category betas from the categorical sensitivity check above (see
## comment at angio_explain_stenosis_categorical.lm).
stenosis_categorical_results_table <- broom::tidy(angio_explain_stenosis_categorical.lm, conf.int = TRUE) %>%
  filter(str_detect(term, "^stenosis_category_factor")) %>%
  mutate(
    Category = str_replace(term, "^stenosis_category_factor", ""),
    `Beta (95% CI)` = sprintf("%.3f (%.3f to %.3f)", estimate, conf.low, conf.high),
    `p-value` = format_p(p.value)
  ) %>%
  select(Category, `Beta (95% CI)`, `p-value`)

print(stenosis_categorical_results_table)

write.csv(
  stenosis_categorical_results_table,
  data_path("Multimodal_Age", "Modality_Comparison", "Explainability_Stenosis_Categorical_Results.csv"),
  row.names = FALSE
)

model.frame(angio_explain_stenosis_categorical.lm) %>% count(stenosis_category_factor, name = "model_N")


############################################################
## REGRESSION-BASED MULTIMODAL FUSION SENSITIVITY ANALYSIS
## Simple-average fusion score (avg_age_gap_1SD, already standardized above)
## vs. a cross-validated regression-based fusion score
############################################################

set.seed(12345)

## Complete-case filter so the simple-average and regression-fusion models
## below are fit on the same patients (mirrors df_compare in the
## modality-comparison section above).
df_fusion <- df_test_all3 %>%
  filter(
    !is.na(survival_years), !is.na(Dead), !is.na(Cath_Age_on_StudyDate), !is.na(Sex),
    !is.na(AngioAgeGap_1SD), !is.na(EchoAgeGap_1SD), !is.na(ECGAgeGap_1SD), !is.na(avg_age_gap_1SD)
  )

cat("Fusion analysis cohort N:", nrow(df_fusion), "\n")
cat("Deaths:", sum(df_fusion$Dead == 1, na.rm = TRUE), "\n")

## Model 1: simple-average fusion score (already re-standardized above)
cox_simple_avg <- coxph(Surv(survival_years, Dead) ~ avg_age_gap_1SD + Cath_Age_on_StudyDate + Sex, data = df_fusion, x = TRUE, y = TRUE)
summary(cox_simple_avg)

## K-fold cross-validated regression-fusion score. Out-of-fold linear
## predictors avoid the optimistic bias of scoring the regression-fusion
## model on the same data it was fit on, so its performance is fairly
## comparable to the simple-average score below.
K <- 5
df_fusion <- df_fusion %>% mutate(fold_id = sample(rep(1:K, length.out = n())), regression_fusion_lp_oof = NA_real_)

for (k in 1:K) {
  train_dat <- df_fusion %>% filter(fold_id != k)
  test_dat <- df_fusion %>% filter(fold_id == k)

  fit_k <- coxph(Surv(survival_years, Dead) ~ AngioAgeGap_1SD + EchoAgeGap_1SD + ECGAgeGap_1SD + Cath_Age_on_StudyDate + Sex, data = train_dat)

  df_fusion$regression_fusion_lp_oof[df_fusion$fold_id == k] <- predict(fit_k, newdata = test_dat, type = "lp")
}

df_fusion <- df_fusion %>% mutate(regression_fusion_lp_oof_scaled = as.numeric(scale(regression_fusion_lp_oof)))

## Model 2: cross-validated regression-fusion score
cox_regression_fusion_oof <- coxph(Surv(survival_years, Dead) ~ regression_fusion_lp_oof_scaled + Cath_Age_on_StudyDate + Sex, data = df_fusion, x = TRUE, y = TRUE)
summary(cox_regression_fusion_oof)

## HR + bootstrap C-index for each fusion score, using the same
## bootstrap_model_metrics() procedure used in the modality-comparison
## section above, so C-index CIs are comparable across every table in this script.
fit_fusion_model_by_name <- function(data, model_name) {
  if (model_name == "Simple average") {
    coxph(Surv(survival_years, Dead) ~ avg_age_gap_1SD + Cath_Age_on_StudyDate + Sex, data = data, x = TRUE, y = TRUE)
  } else if (model_name == "Cross-validated regression-based fusion") {
    coxph(Surv(survival_years, Dead) ~ regression_fusion_lp_oof_scaled + Cath_Age_on_StudyDate + Sex, data = data, x = TRUE, y = TRUE)
  } else {
    stop("Unknown model_name: ", model_name)
  }
}

fusion_model_terms <- c(
  "Simple average" = "avg_age_gap_1SD",
  "Cross-validated regression-based fusion" = "regression_fusion_lp_oof_scaled"
)

extract_fusion_hr <- function(model, term_to_extract, fusion_label, model_label, bootstrap_row) {
  mf <- model.frame(model)

  broom::tidy(model, exponentiate = TRUE, conf.int = TRUE) %>%
    filter(term == term_to_extract) %>%
    transmute(
      Fusion = fusion_label, Model = model_label,
      N = nrow(mf), Deaths = sum(mf[[1]][, "status"], na.rm = TRUE),
      HR = estimate, HR_lower = conf.low, HR_upper = conf.high, p_value = p.value,
      C_index = bootstrap_row$C_index, C_index_lower = bootstrap_row$C_index_lower, C_index_upper = bootstrap_row$C_index_upper
    )
}

fusion_bootstrap_metrics <- bind_rows(
  lapply(names(fusion_model_terms), function(m) bootstrap_model_metrics(df_fusion, m, fit_fusion_model_by_name, B = 1000, times = c(3, 5), seed = 100))
)

fusion_results_table <- bind_rows(
  extract_fusion_hr(cox_simple_avg, "avg_age_gap_1SD", "Simple average", "Age- and sex-adjusted Cox model", fusion_bootstrap_metrics %>% filter(model == "Simple average")),
  extract_fusion_hr(cox_regression_fusion_oof, "regression_fusion_lp_oof_scaled", "Cross-validated regression-based fusion", "Age- and sex-adjusted Cox model", fusion_bootstrap_metrics %>% filter(model == "Cross-validated regression-based fusion"))
) %>%
  mutate(
    `HR per 1-SD fusion score` = sprintf("%.2f (%.2f-%.2f)", HR, HR_lower, HR_upper),
    `p-value` = format_p(p_value, threshold = 0.0001, digits = 4),
    `C-index (95% CI)` = sprintf("%.3f (%.3f-%.3f)", C_index, C_index_lower, C_index_upper)
  ) %>%
  select(Fusion, Model, N, Deaths, `HR per 1-SD fusion score`, `p-value`, `C-index (95% CI)`)

print(fusion_results_table)

write.csv(
  fusion_results_table,
  data_path("Multimodal_Age", "Modality_Comparison", "Regression_Fusion_Sensitivity_Results.csv"),
  row.names = FALSE
)


############################################################
## FOLLOW-UP DURATION: median and IQR for primary analysis cohorts
############################################################

followup_summary <- bind_rows(
  summarize_followup(df_test_cath_patient, "Full angiography test cohort"),
  summarize_followup(df_test_all3, "Three-modality subset")
) %>%
  mutate(`Median follow-up, years (IQR)` = sprintf("%.2f (%.2f-%.2f)", Median_followup_years, Q1_followup_years, Q3_followup_years)) %>%
  select(Cohort, N, Deaths, `Median follow-up, years (IQR)`)

print(followup_summary)


############################################################
## SCHOENFELD RESIDUAL (PROPORTIONAL HAZARDS) TESTS FOR THE MAIN
## THREE-MODALITY SURVIVAL MODELS
############################################################

cox_ph_models <- list(
  "Angiogram age-gap model" = coxph(Surv(survival_years, Dead) ~ AngioAgeGap_1SD + Cath_Age_on_StudyDate + Sex, data = df_test_all3),
  "Echocardiogram age-gap model" = coxph(Surv(survival_years, Dead) ~ EchoAgeGap_1SD + Cath_Age_on_StudyDate + Sex, data = df_test_all3),
  "ECG age-gap model" = coxph(Surv(survival_years, Dead) ~ ECGAgeGap_1SD + Cath_Age_on_StudyDate + Sex, data = df_test_all3),
  "Primary multimodal age-gap model" = coxph(Surv(survival_years, Dead) ~ avg_age_gap_1SD + Cath_Age_on_StudyDate + Sex, data = df_test_all3),
  "Clinically adjusted multimodal age-gap model" = coxph(
    Surv(survival_years, Dead) ~ avg_age_gap_1SD + Cath_Age_on_StudyDate + Sex + CharlsonIndex + PriorCVProcedureDeviceFlag + LVEF,
    data = df_test_all3_explain
  )
)

ph_summary_main <- imap_dfr(cox_ph_models, function(model, model_name) {
  ph <- cox.zph(model)
  ph_table <- as.data.frame(ph$table) %>% rownames_to_column("Term")

  age_gap_term <- ph_table %>% filter(grepl("AgeGap|age_gap", Term)) %>% slice(1)
  global_term <- ph_table %>% filter(Term == "GLOBAL")

  tibble(Model = model_name, Age_gap_term = age_gap_term$Term, Age_gap_PH_p = age_gap_term$p, Global_PH_p = global_term$p)
}) %>%
  mutate(
    Age_gap_PH_p_formatted = ifelse(Age_gap_PH_p < 0.001, "<0.001", sprintf("%.3f", Age_gap_PH_p)),
    Global_PH_p_formatted = ifelse(Global_PH_p < 0.001, "<0.001", sprintf("%.3f", Global_PH_p))
  )

print(ph_summary_main)

ph_summary_main %>%
  transmute(text = paste0(Model, ": age-gap PH p = ", Age_gap_PH_p_formatted, ", global PH p = ", Global_PH_p_formatted)) %>%
  pull(text) %>%
  paste(collapse = "; ") %>%
  cat()

## ph_summary_main above only keeps the age-gap term and the GLOBAL row for
## each model. Print every covariate's Schoenfeld p-value for the clinically
## adjusted multimodal model here to identify which covariate is driving its
## GLOBAL proportional-hazards test result.
cox.zph(cox_ph_models[["Clinically adjusted multimodal age-gap model"]])$table
