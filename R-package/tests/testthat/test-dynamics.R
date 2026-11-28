test_that("M0 and M1 preserve theta for observational memory", {
  for (shape in list(c(2,3,2), c(3,2,1), c(2,4,2))) {
    net <- vmar_mlp_create(shape)
    x <- matrix(0.1, 1, shape[1])
    y <- matrix(0.2, 1, shape[length(shape)])
    memory <- rep(0.05, length(net$theta))
    for (method in c("euler", "rk4")) {
      m0 <- vmar_mlp_dynamic_step(net,x,y,memory,mode="M0",method=method)
      m1 <- vmar_mlp_dynamic_step(net,x,y,memory,mode="M1",method=method)
      expect_equal(m0$network$theta, m1$network$theta, tolerance=1e-12)
      expect_identical(m0$memory, memory)
      expect_true(any(abs(m1$memory-memory) > 1e-12))
      expect_true(m1$observation$accepted)
      m2 <- vmar_mlp_dynamic_step(net,x,y,memory,mode="M2",method=method,
                                  coupling=0.2)
      expect_true(m2$observation$coupling_term_norm_before > 0)
      expect_true(any(abs(m2$network$theta-m1$network$theta) > 1e-12))
    }
  }
})

test_that("M3 reports feedback, retries and confirmed state", {
  net <- vmar_mlp_create(c(2,3,2))
  x <- matrix(c(0.1,-0.1), 1)
  y <- matrix(c(0.2,0.1), 1)
  memory <- rep(0.05, length(net$theta))
  accepted <- vmar_mlp_dynamic_step(net,x,y,memory,mode="M3",method="rk4",
                                  coupling=0.2,
                                  control=list(reduction=0.5,max_attempts=3L,
                                               loss_tolerance=1e6,
                                               memory_threshold=0))
  expect_true(accepted$observation$accepted)
  expect_equal(accepted$observation$field_evaluations, 4)
  expect_equal(accepted$step_id, 1)
  expect_gt(accepted$time, 0)
})
