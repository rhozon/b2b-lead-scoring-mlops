# Causal forest parity: grf against econml's CausalForestDML on the same randomized data.
#
#   Rscript R/grf_parity.R [data folder] [output json]
#
# Reads train.parquet (features, y = ARR within 180 days, y_opp = opportunity within 90 days,
# t = called, e = known chance of a call) and eval.parquet (features of the accounts eligible in
# 2025 Q3 with econml's CATE for both outcomes), written by scripts/run_uplift.py on its first world.
# Fits grf::causal_forest with the known propensity, predicts on the evaluation accounts and writes
# the Pearson and Spearman correlations with econml's CATE.
suppressPackageStartupMessages({
  library(arrow)
  library(grf)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
home <- Sys.getenv("USERPROFILE", Sys.getenv("HOME"))
data_root <- Sys.getenv("LEADS_DATA", file.path(home, "data", "b2b-leads"))
dir_in <- if (length(args) >= 1) args[1] else file.path(data_root, "grf-parity")
out <- if (length(args) >= 2) args[2] else "results/grf_parity.json"

train <- as.data.frame(read_parquet(file.path(dir_in, "train.parquet")))
eval <- as.data.frame(read_parquet(file.path(dir_in, "eval.parquet")))
features <- setdiff(grep("^__", names(train), value = TRUE, invert = TRUE), c("y", "y_opp", "t", "e"))
X <- as.matrix(train[, features])
Xe <- as.matrix(eval[, features])

fit_one <- function(y, econml) {
  set.seed(32)
  cf <- causal_forest(X, y, train$t, W.hat = train$e, num.trees = 2000, seed = 32,
                     num.threads = as.integer(Sys.getenv("GRF_THREADS", "4")))
  tau <- predict(cf, Xe)$predictions
  list(pearson = cor(tau, econml), spearman = cor(tau, econml, method = "spearman"),
       ate_grf = unname(average_treatment_effect(cf)[1]), mean_cate_grf = mean(tau),
       mean_cate_econml = mean(econml))
}

res <- list(
  n_train = nrow(train), n_train_called = sum(train$t), n_eval = nrow(eval),
  grf_version = as.character(packageVersion("grf")),
  arr180 = fit_one(train$y, eval$cate_econml),
  opp90 = fit_one(train$y_opp, eval$cate_econml_opp),
  criterion = "grf and econml CATEs on the same data correlate above 0.9"
)
res$pass_arr180 <- res$arr180$pearson > 0.9
res$pass_opp90 <- res$opp90$pearson > 0.9
write_json(res, out, auto_unbox = TRUE, digits = NA, pretty = TRUE)
cat(toJSON(res, auto_unbox = TRUE, digits = 4), "\n")
