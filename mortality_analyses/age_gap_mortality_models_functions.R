# ============================================================================
# Plot helpers and colors
# ============================================================================

my_colors_single_modality <- c(
  "AI-age 1+ SD younger" = "#1f78b4",   # blue
  "AI-age within 1 SD" = "#e31a1c",     # red
  "AI-age 1+ SD older" = "#33a02c"     # green
)

my_colors_multimodal <- c(
  "2 or more younger" = "#1f78b4",   # blue
  "2 or more older" = "#33a02c",     # green
  "All 3 within" = "#e31a1c",     # red
  "2 within, 1 older" = "#a6cee3",
  "2 within, 1 younger" = "#b2df8a",
  "1 within, 1 older, 1 younger" = "#fb9a99"
)

create_adjusted_plot_single_modality <- function(cox_model, data, group, title, my_colors, age_var, sex_var) {
  library(survival)
  library(survminer)
  library(ggplot2)

  data[[group]] <- factor(data[[group]])
  data[[sex_var]] <- factor(data[[sex_var]])

  median_age <- median(data[[age_var]], na.rm = TRUE)
  ref_sex <- names(which.max(table(data[[sex_var]])))

  newdata <- data.frame(
    grp = factor(levels(data[[group]]), levels = levels(data[[group]])),
    age = rep(median_age, length(levels(data[[group]]))),
    sex = factor(rep(ref_sex, length(levels(data[[group]]))),
                 levels = levels(data[[sex_var]]))
  )

  names(newdata) <- c(group, age_var, sex_var)

  sf <- survfit(
    cox_model,
    newdata = newdata,
    se.fit = TRUE,
    conf.int = 0.95
  )

  legend_labels <- levels(data[[group]])

  p <- ggsurvplot(
    sf,
    data = data,
    conf.int = TRUE,
    risk.table = FALSE,
    xlim = c(0, 8),
    ylim = c(0, 1),
    break.time.by = 1,
    censor = FALSE,
    surv.scale = "percent",
    legend.title = NULL,
    xlab = "Years elapsed",
    ylab = "Survival Probability",
    palette = unname(my_colors)
  )

  p$plot <- p$plot +
    labs(title = title, color = NULL, fill = NULL, linetype = NULL) +
    scale_color_manual(values = unname(my_colors), labels = legend_labels) +
    scale_fill_manual(values = unname(my_colors), guide = "none") +
    theme(
      plot.title = ggtext::element_markdown(hjust = 0.5, size = 16),
      legend.position = c(0.40, 0.10),
      legend.key.width = unit(1, "cm"),
      legend.text = element_text(size = 12),
      axis.title.x = element_text(size = 16),
      axis.title.y = element_text(size = 16),
      axis.text.x = element_text(size = 14),
      axis.text.y = element_text(size = 14)
    ) +
    guides(
      color = guide_legend(title = NULL, nrow = 3),
      linetype = "none",
      fill = "none"
    )

  return(p)
}


create_adjusted_plot_multimodal <- function(cox_model, data, group, title) {
  ggadjustedcurves(cox_model, data = data,
                   variable = group, size = 0.8,
                   fun = 'surv', conf.int = TRUE,
                   xlim = c(0, 8), ylim = c(0, 1), surv.scale = "percent",
                   risk.table = TRUE) +
    labs(title = title) +
    xlab("Years elapsed") +
    ylab("Survival Probability (%)") +
    scale_y_continuous(
      limits = c(0, 1),
      labels = scales::percent_format(accuracy = 1)
    ) +
    scale_color_manual(values=my_colors_multimodal) +
    theme(plot.title = element_text(hjust = 0.5, size = 16),  # Center plot titles
          legend.position = c(0.30, 0.15),             # Position legend below the plot
          panel.spacing.x = unit(5, "cm"),              # Increase spacing between facet columns
          legend.key.width = unit(1, "cm"),             # Adjust width of legend keys
          legend.text = element_text(size = 12),
          axis.title.x = element_text(size = 16),
          axis.title.y = element_text(size = 16),
          axis.text.x = element_text(size = 14),
          axis.text.y = element_text(size = 14)) +
    guides(color = guide_legend(title = NULL, nrow = 7))
}


# ============================================================================
# Age-gap standardization
# ============================================================================

# Per-modality 1-SD age-gap variable + 3-level (younger/within/older) group,
# from a single modality's raw age-gap column.
add_agegap_1sd_vars <- function(
    df,
    agegap_col,
    prefix = NULL,
    younger_label = "AI-age 1+ SD younger",
    within_label  = "AI-age within 1 SD",
    older_label   = "AI-age 1+ SD older"
) {
  if (is.null(prefix)) {
    prefix <- agegap_col
  }

  agegap <- as.numeric(df[[agegap_col]])

  agegap_mean <- mean(agegap, na.rm = TRUE)
  agegap_sd <- sd(agegap, na.rm = TRUE)

  z_col <- paste0(prefix, "_1SD")
  group_col <- paste0(prefix, "_group")

  df[[z_col]] <- (agegap - agegap_mean) / agegap_sd

  df[[group_col]] <- dplyr::case_when(
    df[[z_col]] <= -1 ~ younger_label,
    df[[z_col]] >=  1 ~ older_label,
    TRUE ~ within_label
  )

  df[[group_col]] <- factor(
    df[[group_col]],
    levels = c(
      younger_label,
      within_label,
      older_label
    )
  )

  attr(df[[z_col]], "agegap_mean") <- agegap_mean
  attr(df[[z_col]], "agegap_sd") <- agegap_sd

  return(df)
}

# Bimodal/three-modality composite score: average two or more already-1-SD
# per-modality age gaps, then re-standardize the *composite* to mean 0, SD 1.
#
# Averaging several mean-0/SD-1 variables does not itself produce a
# mean-0/SD-1 result, so every composite built from this function is
# re-standardized before it's used or reported as "per 1-SD."
standardize_composite <- function(df, cols) {
  raw_avg <- rowMeans(df[, cols, drop = FALSE], na.rm = TRUE)
  raw_avg[is.nan(raw_avg)] <- NA_real_
  as.numeric(scale(raw_avg))
}


# ============================================================================
# Formatting helpers
# ============================================================================

format_est_ci <- function(est, lower, upper, digits = 2) {
  paste0(
    round(est, digits),
    " (",
    round(lower, digits),
    "-",
    round(upper, digits),
    ")"
  )
}

format_p <- function(p, threshold = 0.0001, digits = 4) {
  dplyr::case_when(
    is.na(p) ~ NA_character_,
    p < threshold ~ paste0("<", format(threshold, scientific = FALSE)),
    TRUE ~ sprintf(paste0("%.", digits, "f"), p)
  )
}


# ============================================================================
# Cox-model HR extraction
# ============================================================================

# Single age-gap term (e.g. AngioAgeGap_1SD) from a coxph model, with N/deaths
# pulled from the model's own complete-case frame.
extract_agegap_hr <- function(model, term_to_extract, analysis_label, covariates_label) {
  mf <- model.frame(model)

  broom::tidy(model, exponentiate = TRUE, conf.int = TRUE) %>%
    dplyr::filter(term == term_to_extract) %>%
    dplyr::transmute(
      Analysis = analysis_label,
      N = nrow(mf),
      Deaths = sum(mf[[1]][, "status"], na.rm = TRUE),
      Covariates = covariates_label,
      HR = estimate,
      CI_lower = conf.low,
      CI_upper = conf.high,
      p_value = p.value
    )
}

extract_hr <- function(model, term) {
  s <- summary(model)

  data.frame(
    estimate = s$conf.int[term, "exp(coef)"],
    lower_CI = s$conf.int[term, "lower .95"],
    upper_CI = s$conf.int[term, "upper .95"],
    p_value = s$coefficients[term, "Pr(>|z|)"]
  )
}

extract_lm_terms <- function(model, analysis_label, outcome_label, terms_keep) {
  mf <- model.frame(model)

  broom::tidy(model, conf.int = TRUE) %>%
    dplyr::filter(term %in% terms_keep) %>%
    dplyr::transmute(
      Analysis = analysis_label,
      Outcome = outcome_label,
      N = nrow(mf),
      Term = term,
      Beta = estimate,
      CI_lower = conf.low,
      CI_upper = conf.high,
      p_value = p.value
    )
}


# ============================================================================
# Discrimination metrics: Harrell C-index and time-dependent AUC
# ============================================================================

get_cindex <- function(model) {
  as.numeric(summary(model)$concordance[1])
}

get_time_auc <- function(model, data, times = c(3, 5)) {
  lp <- predict(model, newdata = data, type = "lp")

  roc <- timeROC::timeROC(
    T = data$survival_years,
    delta = data$Dead,
    marker = lp,
    cause = 1,
    weighting = "marginal",
    times = times,
    iid = FALSE
  )

  data.frame(
    time_years = times,
    AUC = as.numeric(roc$AUC)
  )
}

get_model_metrics <- function(model, data, model_name, times = c(3, 5)) {
  auc_df <- get_time_auc(model, data, times = times)

  data.frame(
    model = model_name,
    C_index = get_cindex(model),
    AUC_3yr = auc_df$AUC[auc_df$time_years == 3],
    AUC_5yr = auc_df$AUC[auc_df$time_years == 5]
  )
}

# Bootstrap CI for C-index and time-dependent AUC. Used everywhere a
# composite score's discrimination is reported, so C-index/AUC CIs are
# computed the same way across every table.
bootstrap_model_metrics <- function(
    data,
    model_name,
    fit_fn,
    B = 1000,
    times = c(3, 5),
    seed = 1
) {
  set.seed(seed)

  n <- nrow(data)
  boot_results <- vector("list", B)

  for (b in seq_len(B)) {
    idx <- sample(seq_len(n), size = n, replace = TRUE)
    boot_data <- data[idx, ]

    fit <- tryCatch(fit_fn(boot_data, model_name), error = function(e) NULL)

    if (is.null(fit)) {
      boot_results[[b]] <- data.frame(model = model_name, C_index = NA_real_, AUC_3yr = NA_real_, AUC_5yr = NA_real_)
    } else {
      boot_results[[b]] <- tryCatch(
        get_model_metrics(fit, boot_data, model_name, times = times),
        error = function(e) data.frame(model = model_name, C_index = NA_real_, AUC_3yr = NA_real_, AUC_5yr = NA_real_)
      )
    }
  }

  boot_df <- dplyr::bind_rows(boot_results)

  apparent <- get_model_metrics(fit_fn(data, model_name), data, model_name, times = times)

  apparent %>%
    dplyr::mutate(
      C_index_lower = quantile(boot_df$C_index, 0.025, na.rm = TRUE),
      C_index_upper = quantile(boot_df$C_index, 0.975, na.rm = TRUE),
      AUC_3yr_lower = quantile(boot_df$AUC_3yr, 0.025, na.rm = TRUE),
      AUC_3yr_upper = quantile(boot_df$AUC_3yr, 0.975, na.rm = TRUE),
      AUC_5yr_lower = quantile(boot_df$AUC_5yr, 0.025, na.rm = TRUE),
      AUC_5yr_upper = quantile(boot_df$AUC_5yr, 0.975, na.rm = TRUE)
    )
}

# Paired bootstrap comparison of two models fit on the same resampled data
# (so the comparison is paired within each bootstrap replicate, not just two
# independent bootstraps).
paired_bootstrap_compare <- function(
    data,
    model_a,
    model_b,
    fit_fn,
    B = 1000,
    times = c(3, 5),
    seed = 2
) {
  set.seed(seed)

  n <- nrow(data)
  diff_results <- vector("list", B)

  for (b in seq_len(B)) {
    idx <- sample(seq_len(n), size = n, replace = TRUE)
    boot_data <- data[idx, ]

    fit_a <- tryCatch(fit_fn(boot_data, model_a), error = function(e) NULL)
    fit_b <- tryCatch(fit_fn(boot_data, model_b), error = function(e) NULL)

    if (is.null(fit_a) || is.null(fit_b)) {
      diff_results[[b]] <- data.frame(diff_C_index = NA_real_, diff_AUC_3yr = NA_real_, diff_AUC_5yr = NA_real_)
    } else {
      metrics_a <- tryCatch(get_model_metrics(fit_a, boot_data, model_a, times = times), error = function(e) NULL)
      metrics_b <- tryCatch(get_model_metrics(fit_b, boot_data, model_b, times = times), error = function(e) NULL)

      if (is.null(metrics_a) || is.null(metrics_b)) {
        diff_results[[b]] <- data.frame(diff_C_index = NA_real_, diff_AUC_3yr = NA_real_, diff_AUC_5yr = NA_real_)
      } else {
        diff_results[[b]] <- data.frame(
          diff_C_index = metrics_a$C_index - metrics_b$C_index,
          diff_AUC_3yr = metrics_a$AUC_3yr - metrics_b$AUC_3yr,
          diff_AUC_5yr = metrics_a$AUC_5yr - metrics_b$AUC_5yr
        )
      }
    }
  }

  diff_df <- dplyr::bind_rows(diff_results)

  p_two_sided <- function(x) {
    x <- x[!is.na(x)]
    2 * min(mean(x <= 0), mean(x >= 0))
  }

  data.frame(
    comparison = paste(model_a, "minus", model_b),
    diff_C_index = mean(diff_df$diff_C_index, na.rm = TRUE),
    diff_C_index_lower = quantile(diff_df$diff_C_index, 0.025, na.rm = TRUE),
    diff_C_index_upper = quantile(diff_df$diff_C_index, 0.975, na.rm = TRUE),
    diff_C_index_p = p_two_sided(diff_df$diff_C_index),

    diff_AUC_3yr = mean(diff_df$diff_AUC_3yr, na.rm = TRUE),
    diff_AUC_3yr_lower = quantile(diff_df$diff_AUC_3yr, 0.025, na.rm = TRUE),
    diff_AUC_3yr_upper = quantile(diff_df$diff_AUC_3yr, 0.975, na.rm = TRUE),
    diff_AUC_3yr_p = p_two_sided(diff_df$diff_AUC_3yr),

    diff_AUC_5yr = mean(diff_df$diff_AUC_5yr, na.rm = TRUE),
    diff_AUC_5yr_lower = quantile(diff_df$diff_AUC_5yr, 0.025, na.rm = TRUE),
    diff_AUC_5yr_upper = quantile(diff_df$diff_AUC_5yr, 0.975, na.rm = TRUE),
    diff_AUC_5yr_p = p_two_sided(diff_df$diff_AUC_5yr)
  )
}


# ============================================================================
# Subgroup analysis helpers (sex, clinical disease)
# ============================================================================

standardize_binary_subgroup <- function(x) {
  x_chr <- as.character(x)

  dplyr::case_when(
    x_chr %in% c("Positive", "positive", "POSITIVE", "1", "1.0", "TRUE", "True", "true", "Yes", "YES", "yes") ~ "Positive",
    x_chr %in% c("Negative", "negative", "NEGATIVE", "0", "0.0", "FALSE", "False", "false", "No", "NO", "no") ~ "Negative",
    TRUE ~ NA_character_
  )
}

empty_sex_row <- function(sex_label, n_total, n_events, status) {
  tibble::tibble(
    Sex = sex_label,
    N = n_total,
    Deaths = n_events,
    `HR per 1-SD multimodal age gap` = NA_character_,
    `p-value` = NA_character_,
    Status = status
  )
}

run_sex_subgroup_model <- function(data, sex_value, sex_label, composite_col = "avg_age_gap_1SD") {
  df_sub <- data %>%
    dplyr::filter(Sex == sex_value) %>%
    dplyr::filter(
      !is.na(survival_years),
      !is.na(Dead),
      !is.na(.data[[composite_col]]),
      !is.na(Cath_Age_on_StudyDate)
    )

  n_total <- nrow(df_sub)
  n_events <- sum(df_sub$Dead == 1, na.rm = TRUE)

  if (n_total < 20 || n_events < 5) {
    return(empty_sex_row(sex_label, n_total, n_events, "not run: too few patients or events"))
  }

  fit <- try(
    coxph(as.formula(paste0("Surv(survival_years, Dead) ~ ", composite_col, " + Cath_Age_on_StudyDate")), data = df_sub),
    silent = TRUE
  )

  if (inherits(fit, "try-error")) {
    return(empty_sex_row(sex_label, n_total, n_events, "model failed"))
  }

  agegap_row <- broom::tidy(fit, exponentiate = TRUE, conf.int = TRUE) %>%
    dplyr::filter(term == composite_col)

  agegap_row %>%
    dplyr::transmute(
      Sex = sex_label,
      N = n_total,
      Deaths = n_events,
      `HR per 1-SD multimodal age gap` = sprintf("%.2f (%.2f-%.2f)", estimate, conf.low, conf.high),
      `p-value` = format_p(p.value),
      Status = "ok"
    )
}

empty_disease_row <- function(disease, disease_status, n_total, n_events, status) {
  tibble::tibble(
    Disease = disease,
    `Disease status` = disease_status,
    N = n_total,
    Deaths = n_events,
    `HR per 1-SD multimodal age gap` = NA_character_,
    `p-value` = NA_character_,
    Status = status
  )
}

run_disease_subgroup_model <- function(data, disease_name, disease_col, disease_status, composite_col = "avg_age_gap_1SD") {
  df_sub <- data %>%
    dplyr::mutate(disease_status_std = standardize_binary_subgroup(.data[[disease_col]])) %>%
    dplyr::filter(disease_status_std == disease_status) %>%
    dplyr::filter(
      !is.na(survival_years),
      !is.na(Dead),
      !is.na(.data[[composite_col]]),
      !is.na(Cath_Age_on_StudyDate),
      !is.na(Sex)
    )

  n_total <- nrow(df_sub)
  n_events <- sum(df_sub$Dead == 1, na.rm = TRUE)

  if (n_total < 20 || n_events < 5) {
    return(empty_disease_row(disease_name, disease_status, n_total, n_events, "not run: too few patients or events"))
  }

  fit <- try(
    coxph(as.formula(paste0("Surv(survival_years, Dead) ~ ", composite_col, " + Cath_Age_on_StudyDate + Sex")), data = df_sub),
    silent = TRUE
  )

  if (inherits(fit, "try-error")) {
    return(empty_disease_row(disease_name, disease_status, n_total, n_events, "model failed"))
  }

  agegap_row <- broom::tidy(fit, exponentiate = TRUE, conf.int = TRUE) %>%
    dplyr::filter(term == composite_col)

  if (nrow(agegap_row) != 1) {
    return(empty_disease_row(disease_name, disease_status, n_total, n_events, "age-gap term not found"))
  }

  agegap_row %>%
    dplyr::transmute(
      Disease = disease_name,
      `Disease status` = disease_status,
      N = n_total,
      Deaths = n_events,
      `HR per 1-SD multimodal age gap` = sprintf("%.2f (%.2f-%.2f)", estimate, conf.low, conf.high),
      `p-value` = format_p(p.value),
      Status = "ok"
    )
}

clean_true_false <- function(x) {
  dplyr::case_when(
    stringr::str_to_lower(as.character(x)) %in% c("true", "1", "yes", "y") ~ TRUE,
    stringr::str_to_lower(as.character(x)) %in% c("false", "0", "no", "n") ~ FALSE,
    TRUE ~ NA
  )
}

summarize_followup <- function(data, cohort_label, time_col = "survival_years", event_col = "Dead") {
  data %>%
    dplyr::filter(!is.na(.data[[time_col]]), !is.na(.data[[event_col]])) %>%
    dplyr::summarise(
      Cohort = cohort_label,
      N = dplyr::n(),
      Deaths = sum(.data[[event_col]] == 1, na.rm = TRUE),
      Median_followup_years = median(.data[[time_col]], na.rm = TRUE),
      Q1_followup_years = quantile(.data[[time_col]], 0.25, na.rm = TRUE),
      Q3_followup_years = quantile(.data[[time_col]], 0.75, na.rm = TRUE)
    )
}
