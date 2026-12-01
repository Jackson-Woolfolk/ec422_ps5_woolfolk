#lecture work 17

library(tidyverse)
library(fredr)

# 1.
rec <- fredr(series_id = "USREC") |> select(date, USREC = value)
gs10 <- fredr(series_id = "GS10") |> select(date, GS10 = value)
tb3 <- fredr(series_id = "TB3MS") |> select(date, TB3MS = value)
d <- rec |> inner_join(gs10, by = "date") |> inner_join(tb3, by = "date") |>
  filter(date >= as.Date("1954-01-01"), date <= as.Date("2026-10-01")) |>
  mutate(spread = GS10 - TB3MS,
         rec12 = lead(USREC, 12)) 

# 2. Expanding window TS-CV, h = 12
origins <- which(d$date >= as.Date("1984-01-01") & d$date <= as.Date("2023-12-01"))
p_logit <- numeric(length(origins))
for (i in seq_along(origins)) {
  o <- origins[i]
  train <- d[1:(o - 12), ] # outcomes known by month o
  fit <- glm(rec12 ~ spread, family = binomial, data = train)
  p_logit[i] <- predict(fit, newdata = d[o, ], type = "response")
}

# 3. Plot the probabilities against the month being forecast
res <- tibble(target = d$date[origins] + months(12),
              y = d$rec12[origins], p_logit = p_logit)
ggplot(res, aes(x = target)) +
  geom_col(aes(y = y), fill = "grey80", width = 31) + # recession months
  geom_line(aes(y = p_logit), color = "red") +
  labs(x = "Month being forecast", y = "Probability")

# 4. Forecast 12 months after the latest month in the data
fit_all <- glm(rec12 ~ spread, family = binomial, data = d) # skips months with no outcome yet
latest <- tail(d, 1)
latest$date
predict(fit_all, newdata = latest, type = "response")


