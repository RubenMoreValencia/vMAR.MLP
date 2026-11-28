# G1.0-E: bounded experimental evaluation of learning, memory and control.
# Requires vMAR.MLP (R) and vMAR.Core installed or loaded.
# Run from the vMAR.MLP C23 project root:
#   source("reference/run_R_mlp_value_study.R")
#   resultado_e <- vmar_run_mlp_value_study()
#
# This is a descriptive, paired, equal-confirmed-time experiment. Costs are
# observed, NOT matched: it must not be described as an equal-budget study.

vmar_run_mlp_value_study <- function(
    output_directory = "reference/g10e", horizon = 0.5,
    nominal_step = 0.05, maximum_proposals = 200L) {
  stopifnot(is.finite(horizon), horizon > 0,
            is.finite(nominal_step), nominal_step > 0,
            maximum_proposals >= 1)
  if (!exists("vmar_mlp_dynamic_step", mode = "function")) {
    stop("Load vMAR.MLP before executing the study", call. = FALSE)
  }
  architectures <- list(net232 = c(2L, 3L, 2L),
                        net321 = c(3L, 2L, 1L))
  modes <- c("M0", "M1", "M2", "M3")
  methods <- c("euler", "rk4")
  perturbations <- c(-0.2, 0.2)
  summary_rows <- list()
  trace_rows <- list()
  counter <- 0L
  for (shape_id in names(architectures)) {
    widths <- architectures[[shape_id]]
    base <- vmar_mlp_create(widths, activation = "tanh",
                            output_activation = "identity")
    count <- length(base$theta)
    index <- seq_len(count)
    base$theta <- (index-(count+1)/2)*0.025 + ((index %% 3)-1)*0.003
    x <- matrix(0, nrow = 4L, ncol = widths[1L])
    y <- matrix(0, nrow = 4L, ncol = widths[3L])
    for (s in seq_len(4L)) {
      for (j in seq_len(ncol(x))) x[s,j] <- (s-2.5)*0.25+(j-1)*0.1
      for (j in seq_len(ncol(y))) y[s,j] <- (((s+j) %% 3)-1)*0.3
    }
    initial_loss <- vmar_mlp_loss_gradient(base, x, y)$loss
    for (method in methods) for (perturbation in perturbations)
      for (mode in modes) {
        network <- base
        memory <- rep(perturbation, count)
        time <- 0
        step_id <- 0L
        accepted <- rejected <- attempts <- evaluations <- 0L
        coupling_signal <- numeric(0)
        run_trace <- list()
        status <- "reached_target"
        for (proposal in seq_len(maximum_proposals)) {
          remaining <- horizon - time
          if (remaining <= 1e-12) break
          requested <- min(nominal_step, remaining)
          candidate <- vmar_mlp_dynamic_step(
            network, x, y, memory, mode = mode, method = method,
            time = time, step_id = step_id, step = requested,
            eta = 0.8, tau = 1.5, coupling = 0.2,
            control = list(reduction = 0.5, max_attempts = 6L,
                           loss_tolerance = 0, memory_threshold = 0))
          observation <- candidate$observation
          accepted <- accepted + as.integer(observation$accepted)
          rejected <- rejected + observation$rejected
          attempts <- attempts + observation$attempts
          evaluations <- evaluations + observation$field_evaluations
          coupling_signal <- c(coupling_signal,
                               observation$coupling_term_norm_before)
          run_trace[[length(run_trace)+1L]] <- data.frame(
            architecture = shape_id, method = method,
            memory0 = perturbation, mode = mode, proposal = proposal,
            accepted = observation$accepted,
            time_before = observation$time_before,
            time_after = observation$time_after,
            requested_step = observation$requested_step,
            effective_step = observation$effective_step,
            loss_before = observation$loss_before,
            loss_after = observation$loss_after,
            rejected = observation$rejected,
            field_evaluations = observation$field_evaluations,
            memory_norm_before = observation$memory_norm_before,
            coupling_term_norm_before = observation$coupling_term_norm_before)
          if (!observation$accepted) {
            status <- "exhausted_control"
            break
          }
          network <- candidate$network
          memory <- candidate$memory
          time <- candidate$time
          step_id <- candidate$step_id
        }
        if (time < horizon - 1e-12 && status != "exhausted_control")
          status <- "proposal_limit"
        final_loss <- vmar_mlp_loss_gradient(network, x, y)$loss
        counter <- counter + 1L
        summary_rows[[counter]] <- data.frame(
          architecture = shape_id, method = method,
          memory0 = perturbation, mode = mode,
          initial_loss = initial_loss, final_loss = final_loss,
          delta_loss = final_loss-initial_loss,
          time_final = time, reached_target = time >= horizon-1e-12,
          status = status, accepted = accepted, rejected = rejected,
          attempts = attempts, field_evaluations = evaluations,
          memory_norm_final = sqrt(sum(memory^2)),
          mean_coupling_term = mean(coupling_signal))
        trace_rows[[counter]] <- do.call(rbind, run_trace)
      }
  }
  summary <- do.call(rbind, summary_rows)
  trace <- do.call(rbind, trace_rows)

  # Pair only runs reaching the SAME terminal time; preserve failures separately.
  comparable <- summary[summary$reached_target, ]
  baseline <- comparable[comparable$mode == "M0",
                         c("architecture", "method", "memory0", "final_loss")]
  names(baseline)[4] <- "loss_M0"
  contrasts <- merge(comparable, baseline,
                     by = c("architecture", "method", "memory0"))
  contrasts$delta_vs_M0 <- contrasts$final_loss - contrasts$loss_M0
  contrasts <- contrasts[order(contrasts$architecture, contrasts$method,
                               contrasts$memory0, contrasts$mode), ]
  if (nrow(contrasts)) {
    stopifnot(all(abs(contrasts$time_final-horizon) < 1e-12))
    observational <- contrasts[contrasts$mode == "M1", ]
    stopifnot(all(abs(observational$delta_vs_M0) < 1e-10))
  }

  dir.create(output_directory, recursive = TRUE, showWarnings = FALSE)
  utils::write.csv(summary, file.path(output_directory, "summary.csv"), row.names = FALSE)
  utils::write.csv(trace, file.path(output_directory, "trace.csv"), row.names = FALSE)
  utils::write.csv(contrasts, file.path(output_directory, "contrasts.csv"), row.names = FALSE)
  cat("G1.0-E: ", nrow(summary), "paired-policy runs; ",
      sum(summary$reached_target), "reached the common horizon; ",
      nrow(contrasts), "valid equal-time contrasts.\n", sep = "")
  cat("Observed costs are not equal-budget comparisons; no universal benefit claim.\n")
  print(stats::aggregate(
    cbind(final_loss, field_evaluations, rejected) ~ mode + method,
    data = comparable, FUN = mean))
  invisible(list(summary = summary, trace = trace, contrasts = contrasts))
}
