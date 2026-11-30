# Shadow prices (computed 2026-11-29, NOT in the paper for now)

Taken out of the paper on request; kept here in case we add them back.

## Method
1. Solve the MIP. 2. Fix every transfer switch w at its 0/1 answer. 3. Re-solve the remaining LP
(same model, w fixed) and read the duals. The fixed LP matched the MIP cost to within $0.01 on every run.
Settings: all 7 days of 9am snapshots (Nov 23 to 29, 2026), refill rate 0.5, order sizes $1M and $10M.

- Depth shadow price of (exchange v, level k) = how much total cost drops per extra $1 for sale at that level
  = -sum over rounds t of [dual of refill constraint (2a) x (1 + rho(t-1)) + dual of cap constraint (2b)].
- Target shadow price = dual of constraint (3) = cost of buying one more BTC.

## Results (averages over the 7 days)
Savings from $1M more BTC for sale at the cheapest level (L1):

| Exchange | $1M order | $10M order |
|---|---|---|
| Gemini | $872 | $3,271 |
| Bitstamp | $0 | $1,124 |
| Kraken | $0 | $413 |
| Coinbase | $0 | $0 |

Target shadow price: about $60,440 per extra BTC ($1M: $60,438; $10M: $60,463).

Reading: the bottleneck is Gemini's cheapest level (lowest fee, 0.05%, but a very thin book).
Extra depth at Coinbase is worth nothing to the routed plan because its 0.16% fee means the plan avoids it.

## Files
- shadow_prices_depth.csv: per day, size, exchange, level: value_per_dollar
- shadow_prices_target.csv: per day, size: target dual, MIP cost, fixed-w LP cost
