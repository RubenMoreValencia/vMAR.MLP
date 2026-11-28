# G1.1-R: independent R oracle for recovered decision and temporal operators.
# Source in RStudio after devtools::load_all() of vMAR.MLP (>= 0.1.3).
vmar_generate_R_recovery_parity <- function(
    output = "reference/vmar_mlp_recovery_parity.csv") {
  required <- c("vmar_mlp_create", "vmar_mlp_evaluate_actions",
                "vmar_mlp_temporal_windows")
  if (!all(vapply(required, exists, logical(1), mode = "function")))
    stop("Load the vMAR.MLP R package before generating fixtures")
  lines <- "case_id,kind,index,expected"
  append_values <- function(case_id, kind, values) {
    if (!length(values)) stop("Empty parity observation")
    sprintf("%s,%s,%d,%.17g", case_id, kind,
            seq_along(values), as.numeric(values))
  }

  linear <- vmar_mlp_create(c(3L, 1L), output_activation = "identity")
  linear$theta <- c(1, 2, 3, 0)
  before <- linear$theta
  decision <- vmar_mlp_evaluate_actions(
    linear, c(1, 2), matrix(c(0, 1, 2), ncol = 1))
  stopifnot(identical(before, linear$theta), identical(decision$choice, 3L))
  lines <- c(lines,
    append_values("qlinear", "value", decision$values),
    append_values("qlinear", "choice", decision$choice))

  hidden <- vmar_mlp_create(c(3L, 2L, 1L),
                            activation = "tanh", output_activation = "identity")
  k <- seq_along(hidden$theta)
  hidden$theta <- (k - (length(k) + 1) / 2) * 0.025
  allowed <- c(TRUE, FALSE, TRUE, TRUE)
  original <- hidden$theta
  values <- vmar_mlp_evaluate_actions(hidden, c(-0.3, 0.7),
                 matrix(c(-1, 0, 0.5, 1), ncol = 1), allowed)
  stopifnot(identical(original, hidden$theta),
            is.na(values$values[2L]))
  lines <- c(lines,
    append_values("qhidden", "value", values$values[!is.na(values$values)]),
    append_values("qhidden", "choice", values$choice))

  s2 <- matrix(c(1, 10, 2, 20, 3, 30, 4, 40, 5, 50),
               ncol = 2L, byrow = TRUE)
  w2 <- vmar_mlp_temporal_windows(s2, lag = 2L, horizon = 2L)
  # Vectorization in R is column-major; flatten by row, as C expects.
  lines <- c(lines,
    append_values("time2", "x", as.vector(t(w2$x))),
    append_values("time2", "y", as.vector(t(w2$y))))

  s3 <- matrix(0, nrow = 7L, ncol = 3L)
  for (t in seq_len(nrow(s3))) for (j in seq_len(ncol(s3)))
    s3[t, j] <- 10 * t + j / 10
  w3 <- vmar_mlp_temporal_windows(s3, lag = 3L, horizon = 1L)
  lines <- c(lines,
    append_values("time3", "x", as.vector(t(w3$x))),
    append_values("time3", "y", as.vector(t(w3$y))))
  if (length(lines) - 1L != 68L) stop("Unexpected fixture size")
  dir.create(dirname(output), recursive = TRUE, showWarnings = FALSE)
  writeLines(lines, output, useBytes = TRUE)
  cat("G1.1-R independent R-C23 oracle:", length(lines) - 1L,
      "coordinates across four cases.\n")
  invisible(output)
}
