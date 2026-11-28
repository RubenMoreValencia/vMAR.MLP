#' Train an observable configurable multilayer network
#'
#' Runs a bounded sequence of confirmed differential learning proposals,
#' preserving the independent meanings of M0 (baseline), M1 (observational
#' memory), M2 (experimental coupling), and M3 (experimental feedback).
#' Every attempted update is represented in the trajectory. The initial
#' state is always included. Integrator evaluations, not wall-clock costs,
#' are reported.
#'
#' @param network Network from [vmar_mlp_create()].
#' @param x Input matrix with observations in rows.
#' @param y Target matrix with observations in rows.
#' @param mode M0, M1, M2 or M3.
#' @param method Euler or RK4. Euler is the original equivalence reference.
#' @param initial_time Confirmed initial dynamical time.
#' @param target_time Requested final dynamical time, greater than initial time.
#' @param step Positive nominal integration step.
#' @param max_proposals Maximum number of proposed steps.
#' @param initial_memory Scalar initial value for each memory coordinate.
#' @param eta Gradient-flow scale.
#' @param tau Memory relaxation time.
#' @param coupling Feedback strength (M2/M3 only).
#' @param control Control list passed to [vmar_mlp_dynamic_step()].
#' @return A list containing `network`, `memory`, `trajectory` and `summary`.
#'   `summary$status` is `reached_target`, `control_exhausted` or
#'   `proposal_limit`. A successful R call alone does not imply target reached.
#' @export
vmar_mlp_train <- function(
    network, x, y, mode = c("M0", "M1", "M2", "M3"),
    method = c("euler", "rk4"), initial_time = 0, target_time = 0.5,
    step = 0.05, max_proposals = 200L, initial_memory = 0,
    eta = 0.8, tau = 1.5, coupling = 0,
    control = list(reduction = 0.5, max_attempts = 6L,
                   loss_tolerance = 0, memory_threshold = 0)) {
  mode <- match.arg(mode)
  method <- match.arg(method)
  stopifnot(length(initial_time) == 1L, is.finite(initial_time),
            length(target_time) == 1L, is.finite(target_time),
            target_time > initial_time, length(step) == 1L,
            is.finite(step), step > 0, length(max_proposals) == 1L,
            is.finite(max_proposals), max_proposals >= 1,
            max_proposals == floor(max_proposals),
            length(initial_memory) == 1L, is.finite(initial_memory))
  p <- length(network$theta)
  memory <- rep(as.numeric(initial_memory), p)
  initial <- vmar_mlp_loss_gradient(network, x, y)
  point <- function(id, time, loss, gn, mn, cn, h, accepted, rejected, calls) {
    data.frame(proposal_id = id, time = time, loss = loss,
               gradient_norm = gn, memory_norm = mn, coupling_norm = cn,
               effective_step = h, accepted = accepted,
               rejected = rejected, field_evaluations = calls)
  }
  trajectory <- list(point(0L, initial_time, initial$loss,
                           sqrt(sum(initial$gradient^2)),
                           sqrt(sum(memory^2)), 0, 0, FALSE, 0L, 0L))
  time <- initial_time
  step_id <- 0L
  accepted <- rejected <- attempts <- calls <- 0L
  status <- "proposal_limit"
  final_loss <- initial$loss
  for (k in seq_len(max_proposals)) {
    remaining <- target_time - time
    if (remaining <= 1e-12) { status <- "reached_target"; break }
    result <- vmar_mlp_dynamic_step(
      network, x, y, memory = memory, mode = mode, method = method,
      time = time, step_id = step_id, step = min(step, remaining),
      eta = eta, tau = tau, coupling = coupling, control = control)
    o <- result$observation
    network <- result$network
    memory <- result$memory
    time <- result$time
    step_id <- result$step_id
    accepted <- accepted + as.integer(o$accepted)
    rejected <- rejected + o$rejected
    attempts <- attempts + o$attempts
    calls <- calls + o$field_evaluations
    final_loss <- o$loss_after
    trajectory[[length(trajectory) + 1L]] <- point(
      k, time, final_loss, o$gradient_norm_before,
      o$memory_norm_before, o$coupling_term_norm_before,
      o$effective_step, o$accepted, o$rejected, o$field_evaluations)
    if (!o$accepted) { status <- "control_exhausted"; break }
  }
  if (time >= target_time - 1e-12) status <- "reached_target"
  list(network = network, memory = memory,
       trajectory = do.call(rbind, trajectory),
       summary = list(status = status, initial_loss = initial$loss,
                      final_loss = final_loss, final_time = time,
                      accepted = accepted, rejected = rejected,
                      attempts = attempts, field_evaluations = calls))
}
