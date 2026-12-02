# Documented reconstruction of Hsu et al. (2024), CRF + CT.
# See CAUSAL_RULE_FOREST.md. This is not the authors' CRF source code.
if (nzchar(Sys.getenv("CRF_R_LIBRARY")))
  .libPaths(c(Sys.getenv("CRF_R_LIBRARY"), .libPaths()))
suppressPackageStartupMessages(library(htetree))
suppressPackageStartupMessages(library(rpart))

crf_half_split <- function(treatment) {
  growth <- unlist(lapply(0:1, function(arm) {
    ids <- which(treatment == arm)
    if (length(ids) < 2L) stop("Each arm needs two rows for honest splitting")
    sample(ids, floor(length(ids) / 2L))
  }), use.names = FALSE)
  list(growth = growth, estimation = setdiff(seq_along(treatment), growth))
}

# Predict node IDs through the backend's own routing, without interpreting IDs
# as numeric covariates. All first-layer inputs have already been imputed.
crf_nodes <- function(tree, x) {
  copy <- data.table::copy(tree)
  copy$frame$yval <- as.numeric(rownames(copy$frame))
  as.integer(predict(copy, newdata = x, type = "vector"))
}

# New rule categories absent from the final tree's growth sample are missing
# split values. rpart's declared surrogate/majority routing handles them.
crf_align_levels <- function(tree, x) {
  levels <- attr(tree, "xlevels")
  for (name in names(levels))
    x[[name]] <- factor(as.character(x[[name]]), levels = levels[[name]])
  x
}

crf_encode <- function(model, x) {
  out <- lapply(seq_along(model$trees), function(i) {
    tree <- model$trees[[i]]
    ids <- crf_nodes(tree, x)
    factor(paste0("R", ids), levels = paste0("R", rownames(tree$frame)))
  })
  names(out) <- paste0("tree_", seq_along(out))
  as.data.frame(out)
}

fit_crf <- function(x, treatment, outcome, seed = 42L, n_trees = 200L) {
  stopifnot(is.data.frame(x), all(is.finite(as.matrix(x))),
            length(treatment) == nrow(x), length(outcome) == nrow(x),
            all(treatment %in% 0:1), all(is.finite(outcome)))
  set.seed(seed)
  n <- nrow(x)
  sample_size <- floor(n / 10L)
  if (sample_size < 8L) stop("CRF protocol requires at least 80 development rows")
  trees <- vector("list", n_trees)
  samples <- vector("list", n_trees)
  selected <- character(n_trees)
  retries <- integer(n_trees)
  for (i in seq_len(n_trees)) {
    repeat {
      rows <- sample.int(n, sample_size, replace = FALSE)
      if (all(tabulate(treatment[rows] + 1L, nbins = 2L) >= 4L)) break
      retries[i] <- retries[i] + 1L
      if (retries[i] > 10000L) stop("Insufficient arm support in subsamples")
    }
    half <- crf_half_split(treatment[rows])
    growth <- rows[half$growth]
    estimation <- rows[half$estimation]
    feature <- sample(names(x), 1L)
    selected[i] <- feature
    d <- x[, feature, drop = FALSE]
    d$y <- outcome
    trees[[i]] <- honest.causalTree(
      y ~ ., data = d[growth, , drop = FALSE], treatment = treatment[growth],
      est_data = d[estimation, , drop = FALSE], est_treatment = treatment[estimation],
      split.Rule = "CT", split.Honest = TRUE, split.Bucket = TRUE,
      bucketNum = 5L, bucketMax = 100L, cv.option = "CT", cv.Honest = TRUE,
      minsize = 1L, split.alpha = 0.5, cv.alpha = 0.5,
      HonestSampleSize = length(estimation), xval = 0L, cp = 0,
      minsplit = 20L, minbucket = 7L, maxdepth = 30L,
      maxsurrogate = 5L, usesurrogate = 2L)
    samples[[i]] <- list(growth = growth, estimation = estimation)
  }
  model <- list(trees = trees, selected_features = selected,
                forest_samples = samples, sample_retries = retries)
  encoded <- crf_encode(model, x)
  # Constant rule features carry no partition information and factors with one
  # observed level are not accepted by R model.matrix.
  keep <- names(encoded)[vapply(encoded, function(v) length(unique(v)) > 1L, TRUE)]
  d <- encoded[, keep, drop = FALSE]
  # na.causalTree drops every row of a predictor-free model frame. A constant
  # numeric column represents the same unsplittable root without dropping rows.
  if (!length(keep)) d$crf_constant <- 0
  d$y <- outcome
  half <- crf_half_split(treatment)
  growth <- half$growth
  estimation <- half$estimation
  tree <- causalTree(
    y ~ ., data = d[growth, , drop = FALSE], treatment = treatment[growth],
    split.Rule = "CT", split.Honest = TRUE, split.Bucket = TRUE,
    bucketNum = 5L, bucketMax = 100L, cv.option = "CT", cv.Honest = TRUE,
    minsize = 2L, split.alpha = 0.5, cv.alpha = 0.5,
    HonestSampleSize = length(estimation), xval = 10L, cp = 0,
    minsplit = 20L, minbucket = 7L, maxdepth = 30L,
    maxsurrogate = 5L, usesurrogate = 2L)
  before <- nrow(tree$frame)
  selected_cp <- 0
  if (nrow(tree$cptable) > 1L) {
    stopifnot("xerror" %in% colnames(tree$cptable),
              all(is.finite(tree$cptable[, "xerror"])))
    selected_cp <- tree$cptable[which.min(tree$cptable[, "xerror"]), "CP"]
    tree <- prune(tree, cp = selected_cp)
  }
  estimate_data <- crf_align_levels(tree, d[estimation, , drop = FALSE])
  tree <- estimate.causalTree(tree, data = estimate_data,
                             treatment = treatment[estimation])
  stopifnot(all(is.finite(tree$frame$yval)))
  model$final_tree <- tree
  model$final_samples <- half
  model$rule_features <- keep
  model$selected_cp <- selected_cp
  model$final_nodes_before_pruning <- before
  model$seed <- seed
  class(model) <- "crf_reconstruction"
  model
}

predict.crf_reconstruction <- function(object, newdata, ...) {
  encoded <- crf_encode(object, newdata)
  if (!length(object$rule_features)) encoded$crf_constant <- 0
  aligned <- crf_align_levels(object$final_tree, encoded)
  result <- as.numeric(predict(object$final_tree, newdata = aligned, type = "vector"))
  stopifnot(length(result) == nrow(newdata), all(is.finite(result)))
  result
}

crf_cli <- function(args) {
  if (length(args) != 1L) stop("Usage: Rscript causal_rule_forest.R JOB_DIRECTORY")
  root <- args[[1L]]
  config <- jsonlite::fromJSON(file.path(root, "config.json"))
  development <- read.csv(file.path(root, "development.csv"), check.names = FALSE)
  test_x <- read.csv(file.path(root, "test_x.csv"), check.names = FALSE)
  x <- development[, names(test_x), drop = FALSE]
  model <- fit_crf(x, development$treatment, development$outcome,
                   seed = config$seed, n_trees = config$n_trees)
  tau <- predict(model, test_x)
  write.csv(data.frame(tau = tau), file.path(root, "predictions.csv"), row.names = FALSE)
  saveRDS(model, file.path(root, "model.rds"))
  frame <- model$final_tree$frame
  audit <- list(
    r_version = R.version.string, htetree_version = as.character(packageVersion("htetree")),
    n_trees = length(model$trees), n_rule_features = length(model$rule_features),
    forest_nodes = sum(vapply(model$trees, function(v) nrow(v$frame), 1L)),
    forest_nonconstant_trees = sum(vapply(model$trees, function(v) nrow(v$frame) > 1L, TRUE)),
    final_nodes_before_pruning = model$final_nodes_before_pruning,
    final_nodes = nrow(frame), final_leaves = sum(frame$var == "<leaf>"),
    selected_cp = model$selected_cp, sample_retries = sum(model$sample_retries),
    final_growth_n = length(model$final_samples$growth),
    final_estimation_n = length(model$final_samples$estimation),
    all_honest_partitions_disjoint = all(vapply(
      c(model$forest_samples, list(model$final_samples)),
      function(v) length(intersect(v$growth, v$estimation)) == 0L, TRUE)),
    final_rule_features = unique(frame$var[frame$var != "<leaf>"]),
    final_xlevels = attr(model$final_tree, "xlevels"))
  jsonlite::write_json(audit, file.path(root, "audit.json"), auto_unbox = TRUE,
                       pretty = TRUE, digits = 16)
}

if (sys.nframe() == 0L) crf_cli(commandArgs(trailingOnly = TRUE))
