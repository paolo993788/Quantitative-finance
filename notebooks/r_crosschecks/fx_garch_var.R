# Data, backtests and figures of fx_garch_var_r.ipynb.

# ------------------------------------------------------------------------------------ data

# Euro reference rates of the ECB by day, in units of foreign currency for one euro.
ecb_rates <- function() {
  url <- "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip"
  file <- unz(cached_download(url, "eurofxref-hist.zip"), "eurofxref-hist.csv")
  rates <- read.csv(file, na.strings = c("N/A", ""), check.names = FALSE)
  rates <- rates[, names(rates) != "" & !startsWith(names(rates), "V")]
  rates$Date <- as.Date(rates$Date)
  rates[order(rates$Date), ]
}

# ------------------------------------------------------------------------------------ backtests

# Logarithm of p^n, zero when n is zero.
log_power <- function(n, p) if (n > 0) n * log(p) else 0

likelihood_ratio <- function(restricted, free) {
  statistic <- -2 * (restricted - free)
  c(lr = statistic, p_value = pchisq(statistic, 1, lower.tail = FALSE))
}

# Kupiec (1995): is the rate of the exceptions equal to alpha?
kupiec <- function(hits, alpha) {
  n <- length(hits)
  x <- sum(hits)
  log_likelihood <- function(p) log_power(n - x, 1 - p) + log_power(x, p)
  test <- likelihood_ratio(log_likelihood(alpha), log_likelihood(x / n))
  c(exceptions = x, rate = x / n, test)
}

# Christoffersen (1998): does an exception depend on the one of the day before?
christoffersen <- function(hits) {
  counts <- table(factor(head(hits, -1), 0:1), factor(tail(hits, -1), 0:1))  # before, after
  log_likelihood <- function(n, p) log_power(n[1], 1 - p) + log_power(n[2], p)
  rates <- counts[, 2] / rowSums(counts)
  free <- log_likelihood(counts[1, ], rates[1]) + log_likelihood(counts[2, ], rates[2])
  total <- colSums(counts)
  likelihood_ratio(log_likelihood(total, total[2] / sum(total)), unname(free))
}

# ------------------------------------------------------------------------------------ figures

# Volatility estimated in R (thick line) and by the C++ engine (thin line), % a year.
plot_volatility <- function(date, r, python) {
  engines <- c("R (fGarch)", "Python (C++ engine)")
  lines <- data.frame(
    date = rep(date, 2),
    volatility = c(r, python),
    source = factor(rep(engines, each = length(date)), levels = engines)
  )
  ggplot(lines, aes(date, volatility, colour = source, linewidth = source, alpha = source)) +
    geom_line() +
    scale_colour_manual(values = COLORS[2:1]) +
    scale_linewidth_manual(values = c(1.8, 0.4)) +
    scale_alpha_manual(values = c(0.45, 1)) +
    scale_x_date(expand = c(0, 0)) +
    scale_y_continuous(labels = percent, limits = c(0, NA), expand = expansion(mult = c(0, 0.05))) +
    labs(
      title = "R and the C++ engine estimate the same volatility of the euro-dollar rate",
      subtitle = paste(
        "Annualised conditional volatility, GJR-GARCH(1,1) with Student-t innovations,",
        "1999\u20132025"
      ),
      x = NULL, y = NULL
    )
}

# Daily losses and value at risk, % of the book, with the exceptions.
plot_backtest <- function(date, loss, var) {
  days <- data.frame(date, loss, var)
  hits <- days[loss > var, ]
  marks <- c(
    `daily loss` = INK[["context"]], `99% value at risk` = COLORS[1], exception = COLORS[2]
  )
  key <- guide_legend(override.aes = list(linetype = c(1, 1, 0), shape = c(NA, NA, 16)))
  ggplot(days, aes(date)) +
    geom_hline(yintercept = 0, colour = INK[["axis"]], linewidth = 0.4) +
    geom_line(aes(y = loss, colour = "daily loss"), linewidth = 0.3) +
    geom_line(aes(y = var, colour = "99% value at risk"), linewidth = 0.7) +
    geom_point(aes(y = loss, colour = "exception"), data = hits, size = 1.4) +
    scale_colour_manual(values = marks, breaks = names(marks), guide = key) +
    scale_x_date(expand = c(0, 0)) +
    scale_y_continuous(labels = percent) +
    labs(
      title = sprintf(
        "The 99%% value at risk was exceeded on %d of %s days (%.2f%%, against 1%% expected)",
        nrow(hits), format(nrow(days), big.mark = ","), 100 * nrow(hits) / nrow(days)
      ),
      subtitle = paste(
        "Daily loss of the currency book and 500-day historical simulation,", "share of the book"
      ),
      x = NULL, y = NULL
    )
}
