# G1.0-C.1: independently calculated R reference for configured MLP networks.
# Execute from the vMAR.MLP project root after devtools::load_all() of the
# sibling vMAR.MLP.R package. No other neural numerical backend is used.

vmar_generate_R_mlp_parity <- function(
    output = "reference/vmar_mlp_parity.csv") {
  if (!exists("vmar_mlp_create", mode = "function")) {
    stop("Load the vMAR.MLP R package before generating fixtures", call. = FALSE)
  }

  architectures <- list(net232 = c(2L, 3L, 2L),
                        net321 = c(3L, 2L, 1L),
                        net242 = c(2L, 4L, 2L))
  lines <- "case_id,method,kind,index,expected"
  for (case_id in names(architectures)) {
    widths <- architectures[[case_id]]
    network <- vmar_mlp_create(widths, activation = "tanh",
                               output_activation = "identity")
    n <- length(network$theta)
    index <- seq_len(n)
    # Common deterministic coordinates: no assumption about either RNG.
    network$theta <- (index - (n + 1)/2)*0.025 + ((index %% 3)-1)*0.003

    inputs <- matrix(0, nrow = 3L, ncol = widths[1L])
    targets <- matrix(0, nrow = 3L, ncol = widths[length(widths)])
    for (s in seq_len(3L)) {
      for (j in seq_len(ncol(inputs))) {
        inputs[s, j] <- (s-2)*0.25 + (j-1)*0.1
      }
      for (j in seq_len(ncol(targets))) {
        targets[s, j] <- (((s+j) %% 3)-1)*0.3
      }
    }

    prediction <- vmar_mlp_predict(network, inputs[1L, ])
    diagnostics <- vmar_mlp_loss_gradient(network, inputs, targets)
    for (method in c("euler", "rk4")) {
      next_network <- vmar_mlp_step(network, inputs, targets,
                                    method = method, time = 0,
                                    step = 0.05, eta = 0.8)
      observations <- list(prediction = prediction,
                           loss = diagnostics$loss,
                           gradient = diagnostics$gradient,
                           next_theta = next_network$theta)
      for (kind in names(observations)) {
        values <- observations[[kind]]
        lines <- c(lines, sprintf("%s,%s,%s,%d,%.17g", case_id, method,
                                  kind, seq_along(values), values))
      }
    }
  }
  writeLines(lines, output, useBytes = TRUE)
  cat("G1.0-C.1 R-C23 reference generated:", length(lines)-1L,
      "coordinate rows across", length(architectures), "network shapes.\n")
  invisible(output)
}
