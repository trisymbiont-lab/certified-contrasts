source("paper/reproducibility/causal_rule_forest.R")
set.seed(19)
n <- 2000L
x <- data.frame(x1 = runif(n), x2 = runif(n))
t <- rbinom(n, 1L, 0.5)
truth <- ifelse(x$x1 > 0.5, 3, -3)
y <- t * truth + rnorm(n, sd = 0.1)
model <- fit_crf(x, t, y, n_trees = 30L)
prediction <- predict(model, x)
stopifnot(mean((prediction - truth)^2) < 1,
          mean(prediction[x$x1 > 0.6]) > 2,
          mean(prediction[x$x1 < 0.4]) < -2)
for (s in c(model$forest_samples, list(model$final_samples)))
  stopifnot(length(intersect(s$growth, s$estimation)) == 0L)
for (tree in model$trees) {
  ids <- crf_nodes(tree, x)
  expected <- tree$frame$yval[match(as.character(ids), rownames(tree$frame))]
  stopifnot(identical(as.numeric(predict(tree, x)), expected))
}
encoded <- crf_encode(model, x)
stopifnot(all(vapply(encoded, is.factor, TRUE)))
# A bijective rename of the final categorical labels changes no prediction.
renamed <- data.table::copy(model$final_tree)
aligned <- crf_align_levels(renamed, encoded)
xl <- attr(renamed, "xlevels")
for (name in names(xl)) {
  replacement <- paste0("renamed_", seq_along(xl[[name]]))
  levels(aligned[[name]]) <- replacement
  xl[[name]] <- replacement
}
attr(renamed, "xlevels") <- xl
stopifnot(identical(as.numeric(predict(renamed, aligned)), prediction))
path <- tempfile(fileext = ".rds")
saveRDS(model, path)
stopifnot(identical(predict(readRDS(path), x), prediction))
constant <- fit_crf(data.frame(x1 = rep(0, n)), t, y, n_trees = 5L)
ids <- constant$final_samples$estimation
expected <- mean(y[ids][t[ids] == 1L]) - mean(y[ids][t[ids] == 0L])
stopifnot(length(constant$rule_features) == 0L,
          nrow(constant$final_tree$frame) == 1L,
          max(abs(predict(constant, data.frame(x1 = rep(0, n))) - expected)) < 1e-12)
cat("PASS: effect sign/recovery, disjoint samples, leaf routing, categorical labels, RDS roundtrip, constant-feature root\n")
