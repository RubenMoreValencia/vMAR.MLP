test_that("2-3-2 model has multi-output gradients", {
  network <- vmar_mlp_create(c(2, 3, 2))
  expect_length(network$theta, 17)
  expect_length(vmar_mlp_predict(network, c(1, 0)), 2)
  x <- rbind(c(0, 0), c(0, 1), c(1, 0), c(1, 1))
  y <- rbind(c(0, 0), c(1, 0), c(1, 0), c(0, 1))
  result <- vmar_mlp_loss_gradient(network, x, y)
  expect_length(result$gradient, 17)
  epsilon <- 1e-5
  for (i in seq_along(network$theta)) {
    plus <- minus <- network
    plus$theta[i] <- plus$theta[i] + epsilon
    minus$theta[i] <- minus$theta[i] - epsilon
    numeric_gradient <- (vmar_mlp_loss_gradient(plus, x, y)$loss -
                         vmar_mlp_loss_gradient(minus, x, y)$loss)/(2*epsilon)
    expect_equal(result$gradient[i], numeric_gradient, tolerance = 1e-7)
  }
  for (method in c("euler", "rk4")) {
    advanced <- vmar_mlp_step(network, x, y, method = method, step = 0.1)
    expect_lt(vmar_mlp_loss_gradient(advanced, x, y)$loss, result$loss)
  }
})
