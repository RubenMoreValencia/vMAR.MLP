test_that("fixed policy evaluation does not train and masks unavailable actions", {
  net <- vmar_mlp_create(c(3L, 1L), output_activation = "identity")
  net$theta <- c(1, 2, 3, 0)
  original <- net$theta
  actions <- matrix(c(0, 1, 2), ncol = 1)
  result <- vmar_mlp_evaluate_actions(net, c(1, 2), actions)
  expect_equal(result$values, c(5, 8, 11))
  expect_equal(result$choice, 3L)
  expect_equal(net$theta, original)
  masked <- vmar_mlp_evaluate_actions(net, c(1, 2), actions,
                                      c(TRUE, TRUE, FALSE))
  expect_equal(masked$choice, 2L)
  expect_true(is.na(masked$values[3]))
  expect_error(vmar_mlp_evaluate_actions(net, c(1, 2), actions,
                                         rep(FALSE, 3)))
})

test_that("temporal windows preserve causal time/channel ordering", {
  series <- matrix(c(1,10,2,20,3,30,4,40,5,50), ncol = 2, byrow = TRUE)
  windows <- vmar_mlp_temporal_windows(series, lag = 2, horizon = 2)
  expect_equal(windows$x, matrix(c(1,10,2,20,2,20,3,30),
                                  nrow = 2, byrow = TRUE))
  expect_equal(windows$y, matrix(c(4,40,5,50), nrow = 2, byrow = TRUE))
  expect_equal(windows$target_index, c(4, 5))
  expect_error(vmar_mlp_temporal_windows(series, lag = 4, horizon = 2))
})
