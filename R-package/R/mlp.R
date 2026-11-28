#' Create a deterministic multilayer neural network
#'
#' @param layers Positive layer widths including input and output.
#' @param activation Hidden-layer activation, currently tanh or identity.
#' @param output_activation Output activation, currently identity or tanh.
#' @param seed Deterministic R initialization seed. For R-C23 parity,
#'   explicitly supply matching parameter vectors; the initializers differ.
#' @return A list with widths, activation specification, parameter vector.
#' @export
vmar_mlp_create <- function(layers = c(2L, 3L, 2L),
                            activation = "tanh", output_activation = "identity",
                            seed = 42) {
  stopifnot(length(layers) >= 2L, all(is.finite(layers)),
            all(layers > 0), all(layers == as.integer(layers)))
  acts <- c(rep(activation, length(layers)-2L), output_activation)
  stopifnot(all(acts %in% c("tanh", "identity")))
  count <- sum(layers[-length(layers)] * layers[-1L] + layers[-1L])
  # R's native numeric representation cannot multiply arbitrary 64-bit words
  # exactly; reproducible cross-language parity uses explicitly supplied theta.
  # This generator is deterministic in R but not bitwise equal to the C LCG.
  index <- seq_len(count)
  theta <- 0.1 * sin((as.numeric(seed) + 1) * index)
  structure(list(layers = as.integer(layers), acts = acts,
                 theta = as.numeric(theta)), class = "vmar_mlp")
}

.vmar_mlp_phi <- function(z, kind) if (kind == "tanh") tanh(z) else z
.vmar_mlp_dphi <- function(z, kind) if (kind == "tanh") 1 - tanh(z)^2 else rep(1, length(z))

.vmar_mlp_forward <- function(net, x, theta = net$theta) {
  widths <- net$layers
  a <- vector("list", length(widths))
  d <- vector("list", length(widths)-1L)
  a[[1L]] <- as.numeric(x)
  offset <- 1L
  for (l in seq_len(length(widths)-1L)) {
    ni <- widths[l]; no <- widths[l+1L]
    # C order: each input row has no consecutive output weights.
    w <- matrix(theta[offset:(offset+ni*no-1L)], nrow = ni, ncol = no, byrow = TRUE)
    b <- theta[(offset+ni*no):(offset+ni*no+no-1L)]
    z <- as.numeric(a[[l]] %*% w + b)
    a[[l+1L]] <- .vmar_mlp_phi(z, net$acts[l])
    d[[l]] <- .vmar_mlp_dphi(z, net$acts[l])
    offset <- offset + ni*no + no
  }
  list(a = a, d = d)
}

#' Predict using a multilayer network
#' @param network A vmar_mlp network.
#' @param x Numeric vector with input-width coordinates.
#' @return Numeric vector of outputs.
#' @export
vmar_mlp_predict <- function(network, x) {
  stopifnot(length(x) == network$layers[1L], all(is.finite(x)))
  .vmar_mlp_forward(network, x)$a[[length(network$layers)]]
}

#' Multilayer full-batch mean squared loss and analytic gradient
#' @param network A vmar_mlp network.
#' @param x Numeric matrix of sample-major inputs.
#' @param y Numeric matrix of sample-major targets.
#' @return List containing loss and gradient.
#' @export
vmar_mlp_loss_gradient <- function(network, x, y) {
  stopifnot(is.matrix(x), is.matrix(y), nrow(x) > 0L,
            nrow(y) == nrow(x), ncol(x) == network$layers[1L],
            ncol(y) == network$layers[length(network$layers)], all(is.finite(x)),
            all(is.finite(y)), all(is.finite(network$theta)))
  widths <- network$layers; layers <- length(widths)-1L
  gradient <- numeric(length(network$theta)); loss <- 0
  sizes <- widths[-length(widths)] * widths[-1L] + widths[-1L]
  offsets <- cumsum(c(1L, sizes[seq_len(length(sizes) - 1L)]))
  for (s in seq_len(nrow(x))) {
    state <- .vmar_mlp_forward(network, x[s, ])
    error <- state$a[[layers+1L]] - y[s, ]
    loss <- loss + sum(error^2)
    delta <- vector("list", layers)
    delta[[layers]] <- 2*error*state$d[[layers]]/(nrow(x)*ncol(y))
    for (l in rev(seq_len(layers))) {
      ni <- widths[l]; no <- widths[l+1L]; off <- offsets[l]
      gradient[off:(off+ni*no-1L)] <- gradient[off:(off+ni*no-1L)] +
        as.vector(t(outer(state$a[[l]], delta[[l]])))
      gradient[(off+ni*no):(off+ni*no+no-1L)] <-
        gradient[(off+ni*no):(off+ni*no+no-1L)] + delta[[l]]
      if (l > 1L) {
        w <- matrix(network$theta[off:(off+ni*no-1L)], ni, no, byrow = TRUE)
        delta[[l-1L]] <- as.numeric(w %*% delta[[l]]) * state$d[[l-1L]]
      }
    }
  }
  list(loss = loss/(nrow(x)*ncol(y)), gradient = gradient)
}

#' Advance one differential learning step
#' @param network A vmar_mlp network.
#' @param x Numeric input matrix.
#' @param y Numeric target matrix.
#' @param method Euler or RK4.
#' @param time Initial continuous time.
#' @param step Positive integration step.
#' @param eta Positive learning-field scale.
#' @return Updated network (input is not modified).
#' @export
vmar_mlp_step <- function(network, x, y, method = c("euler", "rk4"),
                          time = 0, step = 0.1, eta = 1) {
  method <- match.arg(method)
  stopifnot(is.finite(time), is.finite(step), step > 0, is.finite(eta), eta > 0)
  field <- function(t, theta) {
    current <- network; current$theta <- theta
    -eta*vmar_mlp_loss_gradient(current, x, y)$gradient
  }
  network$theta <- if (method == "euler")
    vMAR.Core::vmar_euler_step(field, time, network$theta, step)
  else vMAR.Core::vmar_rk4_step(field, time, network$theta, step)
  network
}
