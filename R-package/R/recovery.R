#' Evaluate a fixed set of actions without training
#'
#' @param network Existing `vmar_mlp` network, with scalar output.
#' @param state Finite numeric state encoding.
#' @param actions Numeric matrix; rows are candidate action encodings.
#' @param allowed Optional logical vector of permitted actions.
#' @return List with `values` (NA for unavailable actions), `choice` (one-based)
#'   and `evaluated` (number of permitted actions). Ties select the first.
#' @details This is a deterministic, read-only decision evaluator, not a
#'   reinforcement-learning update or a Bellman operator. State/action
#'   encodings are chosen by consumers and are not automatically normalized.
#' @examples
#' net <- vmar_mlp_create(c(3, 1), output_activation = "identity")
#' vmar_mlp_evaluate_actions(net, c(1, 2), matrix(c(0, 1), ncol = 1))
#' @export
vmar_mlp_evaluate_actions <- function(network, state, actions,
                                      allowed = rep(TRUE, nrow(actions))) {
  stopifnot(
    inherits(network, "vmar_mlp"),
    is.numeric(state),
    length(state) > 0L,
    all(is.finite(state)),
    is.matrix(actions),
    is.numeric(actions),
    nrow(actions) > 0L,
    ncol(actions) > 0L,
    all(is.finite(actions)),
    length(state) + ncol(actions) == network$layers[1L],
    network$layers[length(network$layers)] == 1L,
    is.logical(allowed),
    length(allowed) == nrow(actions),
    !anyNA(allowed),
    any(allowed)
  )
  values <- rep(NA_real_, nrow(actions))
  for (i in which(allowed)) {
    values[i] <- vmar_mlp_predict(network, c(state, actions[i, ]))[[1L]]
  }
  if (any(!is.finite(values[allowed]))) stop("Non-finite action value")
  indices <- which(allowed)
  list(values = values, choice = indices[which.max(values[allowed])],
       evaluated = length(indices))
}

#' Build supervised temporal windows
#'
#' @param series Numeric matrix with phenomenon times in rows and channels
#'   in columns, in chronological order.
#' @param lag Positive integer length of each input history.
#' @param horizon Positive integer forecast horizon from the end of history.
#' @return List with sample-major `x`, `y` and one-based `target_index`.
#' @details Input coordinates are ordered by time then channel. The temporal
#'   coordinate is distinct from learning integration time and neural memory.
#'   Fit preprocessing parameters only on the training period to avoid leakage.
#' @examples
#' vmar_mlp_temporal_windows(matrix(1:10, ncol = 2), lag = 2, horizon = 1)
#' @export
vmar_mlp_temporal_windows <- function(series, lag, horizon = 1L) {
  stopifnot(is.matrix(series), is.numeric(series), all(is.finite(series)),
            ncol(series) > 0L, length(lag) == 1L,
            length(horizon) == 1L, is.finite(lag), is.finite(horizon),
            lag >= 1, horizon >= 1, lag == floor(lag),
            horizon == floor(horizon))
  n <- nrow(series)
  if (lag + horizon > n) stop("Insufficient temporal observations")
  rows <- n - lag - horizon + 1L
  x <- matrix(NA_real_, rows, lag * ncol(series))
  y <- matrix(NA_real_, rows, ncol(series))
  for (i in seq_len(rows)) {
    x[i, ] <- as.vector(t(series[i:(i + lag - 1L), , drop = FALSE]))
    y[i, ] <- series[i + lag + horizon - 1L, ]
  }
  list(x = x, y = y,
       target_index = seq_len(rows) + lag + horizon - 1L)
}
