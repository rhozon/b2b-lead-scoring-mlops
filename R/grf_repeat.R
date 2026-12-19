# Repeatability of grf on the parity data: the same causal forest fitted with two seeds.
#
#   Rscript R/grf_repeat.R [data folder] [output json]
#
# Reads train.parquet and eval.parquet as R/grf_parity.R does, fits grf::causal_forest (2000 trees,
# known propensity) with seeds 32 and 7 for each outcome and writes the Pearson and Spearman
# correlations between the two fits on the evaluation accounts.
suppressPackageStartupMessages({
  library(arrow)
  library(grf)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
home <- Sys.getenv("USERPROFILE", Sys.getenv("HOME"))
data_root <- Sys.getenv("LEADS_DATA", file.path(home, "data", "b2b-leads"))
dir_in <- if (length(args) >= 1) args[1] else file.path(data_root, "grf-parity")
out <- if (length(args) >= 2) args[2] else "grf_repeat.json"

train <- as.data.frame(read_parquet(file.path(dir_in, "train.parquet")))
eval <- as.data.frame(read_parquet(file.path(dir_in, "eval.parquet")))
features <- setdiff(grep("^__", names(train), value = TRUE, invert = TRUE), c("y", "y_opp", "t", "e"))
X <- as.matrix(train[, features])
Xe <- as.matrix(eval[, features])
threads <- as.integer(Sys.getenv("GRF_THREADS", "4"))

fit <- function(y, seed) {
  cf <- causal_forest(X, y, train$t, W.hat = train$e, num.trees = 2000, seed = seed, num.threads = threads)
  predict(cf, Xe)$predictions
}
agree <- function(y) {
  a <- fit(y, 32)
  b <- fit(y, 7)
  list(pearson = cor(a, b), spearman = cor(a, b, method = "spearman"))
}

res <- list(grf_version = as.character(packageVersion("grf")), trees = 2000, seeds = c(32, 7),
            arr180 = agree(train$y), opp90 = agree(train$y_opp),
            share_zero_arr180 = mean(train$y == 0), share_zero_opp90 = mean(train$y_opp == 0),
            controls = sum(train$t == 0))
write_json(res, out, auto_unbox = TRUE, digits = NA, pretty = TRUE)
