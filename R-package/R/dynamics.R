#' Differential multilayer learning with optional memory and feedback
#'
#' @param network A network created with [vmar_mlp_create()].
#' @param x Numeric input matrix, observations by rows.
#' @param y Numeric target matrix, observations by rows.
#' @param memory Numeric vector of the same length as network parameters.
#' @param mode One of M0 (baseline), M1 (observation), M2 (experimental
#'   fixed coupling) or M3 (experimental feedback and backtracking).
#' @param method Euler or RK4.
#' @param time Confirmed initial time.
#' @param step_id Confirmed integer update counter.
#' @param step Requested positive integration step.
#' @param eta Positive gradient-flow scale.
#' @param tau Positive memory relaxation time.
#' @param coupling Nonnegative memory-feedback strength (M2/M3 only).
#' @param control List containing reduction, max_attempts, loss_tolerance and
#'   memory_threshold for M3. The requested `step` is the initial trial step.
#' @return List with updated network, memory, confirmed time and step_id,
#'   and an observation detailing accepted/rejected attempts and field cost.
#'   Rejected proposals leave the confirmed state unchanged.
#' @export
vmar_mlp_dynamic_step <- function(
    network, x, y, memory = numeric(length(network$theta)),
    mode = c("M0", "M1", "M2", "M3"), method = c("euler", "rk4"),
    time = 0, step_id = 0L, step = 0.05,
    eta = 0.8, tau = 1.5, coupling = 0,
    control = list(reduction = 0.5, max_attempts = 6L,
                   loss_tolerance = 0, memory_threshold = 0)) {

  mode <- match.arg(mode)
  method <- match.arg(method)
  p <- length(network$theta)
  stopifnot(is.numeric(memory), length(memory) == p, all(is.finite(memory)),
            is.finite(time), length(time) == 1L,
            is.finite(step), length(step) == 1L, step > 0,
            is.finite(eta), length(eta) == 1L, eta > 0,
            is.finite(tau), length(tau) == 1L, tau > 0,
            is.finite(coupling), length(coupling) == 1L, coupling >= 0,
            length(step_id) == 1L, is.finite(step_id),
            step_id >= 0, step_id == floor(step_id))

  before <- vmar_mlp_loss_gradient(network, x, y)
  old_loss <- before$loss
  memory_norm <- sqrt(sum(memory^2))
  observation <- list(
    accepted = FALSE, attempts = 0L, rejected = 0L,
    field_evaluations = 0L, time_before = time, time_after = time,
    requested_step = step, effective_step = step,
    loss_before = old_loss, loss_after = old_loss,
    gradient_norm_before = sqrt(sum(before$gradient^2)),
    memory_norm_before = memory_norm,
    coupling_term_norm_before =
      if (mode %in% c("M2", "M3")) eta*coupling*memory_norm else 0
  )
  augmented <- mode != "M0"
  initial_state <- if (augmented) c(network$theta, memory) else network$theta
  field <- function(t, state) {
    candidate_network <- network
    candidate_network$theta <- state[seq_len(p)]
    gradient <- vmar_mlp_loss_gradient(candidate_network, x, y)$gradient
    intervention <- if (mode %in% c("M2", "M3"))
      coupling * state[p + seq_len(p)] else rep(0, p)
    theta_dot <- -eta*(gradient + intervention)
    if (!augmented) return(theta_dot)
    c(theta_dot, (gradient - state[p + seq_len(p)])/tau)
  }

  trial_step <- step
  max_attempts <- 1L
  if (mode == "M3") {
    stopifnot(is.list(control),
              is.finite(control$reduction), control$reduction > 0,
              control$reduction < 1,
              is.finite(control$max_attempts), control$max_attempts >= 1,
              control$max_attempts == floor(control$max_attempts),
              is.finite(control$loss_tolerance), control$loss_tolerance >= 0,
              is.finite(control$memory_threshold), control$memory_threshold >= 0)
    max_attempts <- as.integer(control$max_attempts)
    if (control$memory_threshold > 0 &&
        max(abs(memory)) > control$memory_threshold) {
      trial_step <- trial_step * control$reduction
    }
  }
  integrator <- if (method == "euler")
    vMAR.Core::vmar_euler_step else vMAR.Core::vmar_rk4_step
  for (attempt in seq_len(max_attempts)) {
    candidate <- integrator(field, time, initial_state, trial_step)
    candidate_network <- network
    candidate_network$theta <- candidate[seq_len(p)]
    candidate_loss <- vmar_mlp_loss_gradient(candidate_network, x, y)$loss
    observation$attempts <- observation$attempts + 1L
    observation$field_evaluations <- observation$field_evaluations +
      if (method == "euler") 1L else 4L
    observation$effective_step <- trial_step
    if (mode != "M3" ||
        candidate_loss <= old_loss + control$loss_tolerance) {
      network <- candidate_network
      if (augmented) memory <- candidate[p + seq_len(p)]
      time <- time + trial_step
      step_id <- step_id + 1L
      observation$accepted <- TRUE
      observation$time_after <- time
      observation$loss_after <- candidate_loss
      break
    }
    observation$rejected <- observation$rejected + 1L
    trial_step <- trial_step*control$reduction
  }
  list(network = network, memory = memory, time = time,
       step_id = step_id, observation = observation)
}
