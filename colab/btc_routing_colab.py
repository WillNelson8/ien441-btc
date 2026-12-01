# ==========================================================================================
# IEN 441 - Optimal Cross-Venue Execution of BTC
# Google Colab notebook, one cell per block below.
# Paste each block that starts with "# %% CELL" into its own Colab cell and run them in order.
# ==========================================================================================


# %% CELL 1 - Install and import the tools ------------------------------------------------
# PuLP builds the optimization model and solves it with the free CBC solver.
# (In Colab, the line below installs PuLP. The "!" means "run this as a terminal command".)
# Use the exact version this notebook was tested with. If Colab already had another
# version loaded, do Runtime > Restart session after this cell, then run all again.
# !pip install pulp==3.3.2

import pulp
import pandas as pd
print("PuLP version:", pulp.__version__)


# %% CELL 2 - Load the price levels (levels.csv) -----------------------------------------
# levels.csv is in the GitHub repo "ien441-btc-snapshots". It holds every snapshot already
# split into 10 price levels per exchange (made by make_levels_csv.py, updated every day).
#
# This cell reads it straight from GitHub, so you never download or upload it.
# The repo is private, so Colab needs a GitHub token (set up once):
#   1) On GitHub: Settings > Developer settings > Fine-grained tokens > Generate new token.
#      Repository access: only ien441-btc-snapshots.  Permissions: Contents = Read-only.
#   2) In Colab: click the key icon on the left (Secrets), add a secret named GITHUB_TOKEN,
#      paste the token as its value, and turn on "Notebook access".
# If that does not work, the cell opens a file picker so you can upload the CSV instead.

import io

REPO = "WillNelson8/ien441-btc-snapshots"

def load_csv(name):
    # read a CSV from the GitHub repo (in Colab) or from this folder (on a laptop)
    try:
        from google.colab import userdata, files      # only works inside Colab
    except ImportError:
        return pd.read_csv(name)                      # on a laptop: the file next to this notebook
    try:
        import requests
        token = userdata.get("GITHUB_TOKEN")
        url = f"https://raw.githubusercontent.com/{REPO}/main/{name}"
        r = requests.get(url, headers={"Authorization": f"token {token}"}, timeout=30)
        r.raise_for_status()
        print(f"Loaded {name} from GitHub")
        return pd.read_csv(io.StringIO(r.text))
    except Exception as e:
        print(f"Could not read {name} from GitHub ({e}). Upload it instead:")
        uploaded = files.upload()                     # opens a file picker
        return pd.read_csv(io.BytesIO(list(uploaded.values())[0]))

levels_df = load_csv("levels.csv")
SNAPSHOTS = sorted(levels_df["snapshot"].unique())
print("Snapshots in the file (date_time in UTC; 1400 = 9:00 am Eastern):")
for name in SNAPSHOTS:
    print("  ", name)

# Pick the snapshot to use. The last one in the list is the newest.
SNAPSHOT = SNAPSHOTS[-1]
print("\nUsing snapshot:", SNAPSHOT)


# %% CELL 3 - Settings you can change ------------------------------------------------------

EXCHANGES = ["Coinbase", "Kraken", "Gemini", "Bitstamp"]
START = "Coinbase"          # the whole budget starts here

ROUNDS = list(range(1, 11))  # 10 one-hour rounds: round 1 = 9am, ..., round 10 = 6pm
HOURS = {1: "9am", 2: "10am", 3: "11am", 4: "12pm", 5: "1pm",
         6: "2pm", 7: "3pm", 8: "4pm", 9: "5pm", 10: "6pm"}

LEVELS = list(range(1, 11))  # 10 price levels (bands)

# Taker fee = the % fee an exchange charges when you buy right away.
# Fees go down as your 30-day trading volume goes up, so we pick ONE volume for every exchange:
# a desk that trades about $25M of crypto per 30 days. Each number is the tier that $25M lands in,
# from each exchange's own fee page (checked Nov 22, 2026):
#   Coinbase Exchange  $15M-$75M tier   help.coinbase.com/en/exchange/trading-and-funding/exchange-fees
#   Kraken Pro         Tier 12 ($10M+)  kraken.com/pro/fees
#   Gemini ActiveTrader $20M tier       gemini.com/fees/activetrader-fee-schedule
#   Bitstamp           > $20M tier      bitstamp.net/fee-schedule (same in the Nov 24, 2026 update)
TAKER_FEE = {
    "Coinbase": 0.0016,     # 0.16%
    "Kraken":   0.0010,     # 0.10%
    "Gemini":   0.0005,     # 0.05%
    "Bitstamp": 0.0010,     # 0.10%
}

# Cash moves between exchanges by USD bank wire.
# Cost of one transfer = withdrawal fee at the sending exchange + deposit fee at the receiving one.
WIRE_OUT = {                # flat $ fee to send a USD wire out of each exchange
    "Coinbase": 25.0,       # Coinbase Exchange fee page: wire withdrawal $25
    "Kraken":   4.0,        # Kraken support "Cash withdrawal fees": FedWire $4
    "Gemini":   25.0,       # Gemini support: $25 wire withdrawal processing fee
    "Bitstamp": 25.0,       # Bitstamp: 0.1% of the amount, minimum $25. We use the $25 minimum
}                           #   (the model never sends cash out of Bitstamp, so this rarely matters)
WIRE_IN = {                 # flat $ fee to receive a USD wire at each exchange
    "Coinbase": 10.0,       # Coinbase Exchange fee page: wire deposit $10
    "Kraken":   0.0,        # Kraken support "Cash deposit options": FedWire deposit free
    "Gemini":   0.0,        # Gemini support: no fee on wire deposits
    "Bitstamp": 300.0,      # Bitstamp: 0.05% of the deposit, max $300. Any deposit of $600K or more
}                           #   pays exactly $300, so we use $300 (a little high for small deposits)

# F[v,u] = flat fee for one transfer from v to u (the F in the model, one per route)
TRANSFER_FEE = {(v, u): WIRE_OUT[v] + WIRE_IN[u] for v in EXCHANGES for u in EXCHANGES if v != u}

GOAL_BTC = 100              # D: how much BTC the desk must buy
REFILL = 0.5                # rho: share of each price level that comes back every hour (0 to 1)


# %% CELL 4 - Get p and q for each exchange and level -------------------------------------
# From levels.csv, for the chosen snapshot:
#   q = dollars of BTC for sale in that level
#   p = average price of that level, plus the exchange's taker fee

def make_books(snapshot):
    rows = levels_df[levels_df["snapshot"] == snapshot]
    books = {}
    for v in EXCHANGES:
        books[v] = {}
        for k in LEVELS:
            r = rows[(rows["exchange"] == v) & (rows["level"] == k)].iloc[0]
            books[v][k] = {"q": r["q_dollars"],
                           "p": r["avg_price"] * (1 + TAKER_FEE[v]),
                           "p_no_fee": r["avg_price"]}
    return books

books = make_books(SNAPSHOT)

# show the levels as a table: dollars for sale ($M) at each level, per exchange
table = pd.DataFrame({v: {k: round(books[v][k]["q"] / 1e6, 2) for k in LEVELS} for v in EXCHANGES})
table.index.name = "level"
print("Dollars for sale at each level ($ millions), snapshot", SNAPSHOT)
print(table)


# %% CELL 5 - The model ---------------------------------------------------------------------
# This is the mixed-integer program from the paper, written in PuLP.
# solve_model(goal, refill, budget, coinbase_only) returns the plan and its cost.

def solve_model(goal, refill, budget, coinbase_only=False):
    model = pulp.LpProblem("btc_routing", pulp.LpMinimize)
    pairs = [(v, u) for v in EXCHANGES for u in EXCHANGES if v != u]   # 12 transfer routes
    M = budget                                                        # big number = total cash

    # ----- decision variables -----
    # x[v,k,t] = dollars spent at exchange v, level k, round t
    x = {v: {k: {t: pulp.LpVariable(f"x_{v}_{k}_{t}", lowBound=0) for t in ROUNDS}
                 for k in LEVELS} for v in EXCHANGES}
    # y[v,u,t] = dollars sent from exchange v to exchange u in round t
    y = {(v, u): {t: pulp.LpVariable(f"y_{v}_{u}_{t}", lowBound=0) for t in ROUNDS} for (v, u) in pairs}
    # B[v,t] = cash left at exchange v at the end of round t
    B = {v: {t: pulp.LpVariable(f"B_{v}_{t}", lowBound=0) for t in ROUNDS} for v in EXCHANGES}
    # w[v,u,t] = 1 if any money is sent from v to u in round t (binary)
    w = {(v, u): {t: pulp.LpVariable(f"w_{v}_{u}_{t}", cat=pulp.LpBinary) for t in ROUNDS}
         for (v, u) in pairs}

    # ----- objective: dollars spent on BTC + transfer fees -----
    model += (pulp.lpSum(x[v][k][t] for v in EXCHANGES for k in LEVELS for t in ROUNDS)
              + pulp.lpSum(TRANSFER_FEE[pr] * w[pr][t] for pr in pairs for t in ROUNDS))

    # ----- (4) start: all cash at Coinbase, $0 elsewhere -----
    start_cash = {v: (budget if v == START else 0) for v in EXCHANGES}

    for v in EXCHANGES:
        for t in ROUNDS:
            # ----- (1) flow: cash now = cash before + arrivals from last round - sent - spent -----
            cash_before = start_cash[v] if t == 1 else B[v][t - 1]
            arrived = pulp.lpSum(y[(u, v)][t - 1] for u in EXCHANGES if u != v) if t > 1 else 0
            sent = pulp.lpSum(y[(v, u)][t] for u in EXCHANGES if u != v)
            spent = pulp.lpSum(x[v][k][t] for k in LEVELS)
            model += B[v][t] == cash_before + arrived - sent - spent

    for v in EXCHANGES:
        for k in LEVELS:
            q = books[v][k]["q"]
            for t in ROUNDS:
                # ----- (2a) refill: bought so far <= 9am amount + refills since -----
                model += pulp.lpSum(x[v][k][s] for s in ROUNDS if s <= t) <= q + refill * (t - 1) * q
                # ----- (2b) full-level cap: never buy more than a full level in one round -----
                model += x[v][k][t] <= q

    # ----- (3) target: BTC bought >= goal -----
    model += pulp.lpSum(x[v][k][t] * (1 / books[v][k]["p"])
                        for v in EXCHANGES for k in LEVELS for t in ROUNDS) >= goal

    # ----- (5) fee switch: if money is sent (y > 0) then w = 1 -----
    for pr in pairs:
        for t in ROUNDS:
            model += y[pr][t] <= M * w[pr][t]
            if coinbase_only:
                model += y[pr][t] == 0            # baseline: no transfers allowed

    model.solve(pulp.PULP_CBC_CMD(msg=False))
    status = pulp.LpStatus[model.status]
    if status != "Optimal":
        return {"status": status}

    # ----- collect the answer in plain Python numbers -----
    buys = {(v, k, t): x[v][k][t].value() for v in EXCHANGES for k in LEVELS for t in ROUNDS
            if x[v][k][t].value() > 0.01}
    moves = {(v, u, t): y[(v, u)][t].value() for (v, u) in pairs for t in ROUNDS
             if y[(v, u)][t].value() > 0.01}
    cash = {(v, t): B[v][t].value() for v in EXCHANGES for t in ROUNDS}
    n_transfers = len(moves)      # count the transfers that actually moved money
    return {"status": status, "cost": pulp.value(model.objective), "buys": buys, "moves": moves,
            "cash": cash, "n_transfers": n_transfers, "budget": budget,
            "variables": len(model.variables()), "constraints": len(model.constraints)}


def run(goal, refill):
    # 1) Baseline: buy everything at Coinbase (huge budget so cash is never the problem)
    base = solve_model(goal, refill, budget=1e12, coinbase_only=True)
    if base["status"] != "Optimal":
        return None, None
    # 2) Smart plan: budget = 120% of the baseline cost, all of it starting at Coinbase
    best = solve_model(goal, refill, budget=1.2 * base["cost"])
    return best, base


# %% CELL 6 - Run it and show the path and the cost breakdown ------------------------------

def show(best, base):
    if best is None or best["status"] != "Optimal":
        print("No plan found: the goal is bigger than what these order books can supply.")
        return
    print(f"Model size: {best['variables']} variables, {best['constraints']} constraints\n")

    # ---- the path, hour by hour ----
    print("PATH THE MODEL TOOK")
    for t in ROUNDS:
        lines = []
        for v in EXCHANGES:
            spent = sum(d for (vv, k, tt), d in best["buys"].items() if vv == v and tt == t)
            if spent > 0:
                btc = sum(d / books[v][k]["p"] for (vv, k, tt), d in best["buys"].items() if vv == v and tt == t)
                lvls = sorted(k for (vv, k, tt) in best["buys"] if vv == v and tt == t)
                word = "level" if len(lvls) == 1 else "levels"
                lines.append(f"bought {btc:.2f} BTC at {v} ({word} {', '.join(map(str, lvls))})")
        for (v, u, tt), d in best["moves"].items():
            if tt == t:
                lines.append(f"sent ${d:,.0f} from {v} to {u} (arrives next hour, fee ${TRANSFER_FEE[(v, u)]:,.0f})")
        if lines:
            print(f"  {HOURS[t]:>5}: " + "; ".join(lines))

    # ---- the cost breakdown ----
    btc_total = sum(d / books[v][k]["p"] for (v, k, t), d in best["buys"].items())
    before_fees = sum(d / books[v][k]["p"] * books[v][k]["p_no_fee"] for (v, k, t), d in best["buys"].items())
    trading_fees = sum(best["buys"].values()) - before_fees
    best_price = min(books[v][1]["p_no_fee"] for v in EXCHANGES if books[v][1]["q"] > 0)
    at_best = btc_total * best_price
    transfer_fees = sum(TRANSFER_FEE[(v, u)] for (v, u, t) in best["moves"])

    print("\nCOST BREAKDOWN")
    print(f"  {btc_total:.2f} BTC at the best 9am price   ${at_best:,.0f}")
    print(f"  Extra for higher price levels      ${before_fees - at_best:,.0f}")
    print(f"  Trading fees                       ${trading_fees:,.0f}")
    print(f"  Transfer fees ({round(best['n_transfers'])})                  ${transfer_fees:,.0f}")
    print(f"  TOTAL                              ${best['cost']:,.0f}")
    print(f"\n  Coinbase only: ${base['cost']:,.0f}.   Saved: ${base['cost'] - best['cost']:,.0f}")

best, base = run(GOAL_BTC, REFILL)
show(best, base)


# %% CELL 7 - Experiments: order size x refill rate -----------------------------------------
# Runs the model for each order size and refill rate and shows how much routing saves.
# (Order sizes are in dollars and turned into BTC with the Coinbase 9am price.)

ORDER_SIZES = [100_000, 500_000, 1_000_000, 5_000_000, 10_000_000, 25_000_000]
REFILL_RATES = [0, 0.25, 0.5, 1]
rows_cb = levels_df[(levels_df["snapshot"] == SNAPSHOT) & (levels_df["exchange"] == "Coinbase")]
price = rows_cb["mid"].iloc[0]

rows = []
for size in ORDER_SIZES:
    for rho in REFILL_RATES:
        goal = size / price
        b, cb = run(goal, rho)
        if b is None or b["status"] != "Optimal":
            rows.append({"order $": size, "refill": rho, "result": "not enough BTC for sale"})
            continue
        rows.append({"order $": size, "refill": rho, "BTC": round(goal, 2),
                     "smart plan $": round(b["cost"]), "Coinbase only $": round(cb["cost"]),
                     "saved $": round(cb["cost"] - b["cost"]),
                     "saved %": round(100 * (cb["cost"] - b["cost"]) / cb["cost"], 3),
                     "transfers": round(b["n_transfers"])})

results = pd.DataFrame(rows)
print(results.to_string(index=False))


# %% CELL 8 - Run every snapshot and average the results ------------------------------------
# For each snapshot in levels.csv: solve the model and the Coinbase-only baseline,
# then show the average savings and the lowest/highest day.
# USE = the snapshots to run: the seven 9 am snapshots in the paper (Nov 23 to Nov 29, 2026).

USE = [s for s in SNAPSHOTS if s.endswith("_1400") and "2026-11-23" <= s[:10] <= "2026-11-29"]
SIZE = 10_000_000          # order size in dollars
RHO = REFILL

per_day = []
for name in USE:
    books = make_books(name)                                    # the model reads this global
    mid = levels_df[(levels_df["snapshot"] == name) & (levels_df["exchange"] == "Coinbase")]["mid"].iloc[0]
    b, cb = run(SIZE / mid, RHO)
    if b is None or b["status"] != "Optimal":
        per_day.append({"snapshot": name, "result": "not enough BTC for sale"})
        continue
    per_day.append({"snapshot": name, "saved $": round(cb["cost"] - b["cost"]),
                    "saved %": round(100 * (cb["cost"] - b["cost"]) / cb["cost"], 4),
                    "transfers": round(b["n_transfers"])})

per_day = pd.DataFrame(per_day)
print(per_day.to_string(index=False))
if "saved %" in per_day:
    print(f"\nAverage saved: ${per_day['saved $'].mean():,.0f} ({per_day['saved %'].mean():.4f}%)")
    print(f"Lowest day:    ${per_day['saved $'].min():,.0f}     Highest day: ${per_day['saved $'].max():,.0f}")
    print(f"Days with a transfer: {(per_day['transfers'] > 0).sum()} of {len(per_day)}")
books = make_books(SNAPSHOT)   # put the chosen snapshot back for the other cells


# %% CELL 9 - Visual: watch the plan hour by hour -----------------------------------------
# Fill in the form on the right (pick a day, order size, refill rate), then run this cell.
# The chart shows the time-expanded network:
#   rows    = the 4 exchanges, columns = the 10 hours
#   circle  = cash sitting at that exchange at the start of that hour (bigger = more cash)
#   arrow   = cash sent to another exchange (arrives the next hour); the numbered list above the
#             chart gives the amount and the transfer fee of each arrow
#   text under a circle = BTC bought there that hour and which price levels were used
# Press Play (or drag the slider) to step through the day. The path and cost breakdown print below.
# Run Cells 1 to 6 first.

DAY = "2026-11-28"          # @param {type:"date"}
BTC_TO_BUY = 100            # @param {type:"number"}
REFILL_RATE = 0.5           # @param {type:"slider", min:0, max:1, step:0.05}

import plotly.graph_objects as go

BLUE, LIGHT, PALE, GREY, INK = "#1f5fbf", "#9cc0f0", "#e8f0fc", "#d5d9e0", "#1b2a41"


def et_time(name):
    # snapshot names are UTC, e.g. 2026-11-23_1400 -> 9:00 am Eastern on Nov 23
    return pd.to_datetime(name, format="%Y-%m-%d_%H%M").tz_localize("UTC").tz_convert("America/New_York")


def money(d):
    return f"${d/1e6:,.2f}M" if d >= 1e6 else f"${d/1e3:,.0f}K" if d >= 1e3 else f"${d:,.0f}"


def build_figure(best, base, name, goal, rho):
    start = et_time(name)
    hour_label = {t: (start + pd.Timedelta(hours=t - 1)).strftime("%-I %p").lower() for t in ROUNDS}
    row = {v: len(EXCHANGES) - i for i, v in enumerate(EXCHANGES)}       # Coinbase on top

    # cash at the start of each hour = cash left last hour + cash that arrived this hour
    cash_start = {}
    for v in EXCHANGES:
        for t in ROUNDS:
            if t == 1:
                cash_start[v, t] = best["budget"] if v == START else 0.0
            else:
                arrived = sum(d for (a, b, tt), d in best["moves"].items() if b == v and tt == t - 1)
                cash_start[v, t] = best["cash"][v, t - 1] + arrived
    biggest = max(cash_start.values())

    # BTC bought and levels used at each exchange each hour
    bought = {}
    for (v, k, t), d in best["buys"].items():
        btc, lv = bought.get((v, t), (0.0, []))
        bought[v, t] = (btc + d / books[v][k]["p"], lv + [k])

    def frame_parts(now):
        # everything drawn when the animation is at hour `now`
        xs, ys, sizes, colors, texts, hovers = [], [], [], [], [], []
        for v in EXCHANGES:
            for t in ROUNDS:
                c = cash_start[v, t]
                xs.append(t); ys.append(row[v])
                sizes.append(10 + 34 * (c / biggest) ** 0.5 if c > 1 else 7)
                if t > now:
                    colors.append(GREY); texts.append("")
                else:
                    colors.append(BLUE if c > 1 else LIGHT)
                    texts.append(money(c) if c > 1 else "")
                hovers.append(f"{v}, {hour_label[t]}<br>cash at start: {money(c)}")
        nodes = go.Scatter(x=xs, y=ys, mode="markers+text", text=texts, textposition="top center",
                           textfont=dict(size=11, color=INK), hovertext=hovers, hoverinfo="text",
                           marker=dict(size=sizes, color=colors, line=dict(width=1, color="white")))
        # every frame has the same labels in the same order (Plotly matches them by position);
        # labels for hours that have not happened yet are hidden with visible=False
        notes = []
        for (v, t), (btc, lv) in sorted(bought.items(), key=lambda b: (b[0][1], b[0][0])):   # BTC bought
            lv = sorted(set(lv))
            levels = f"L{lv[0]}" if len(lv) == 1 else f"L{lv[0]}-{lv[-1]}"
            amount = f"{btc:.1f}" if btc >= 1 else f"{btc:.2f}"
            notes.append(dict(x=t, y=row[v] - 0.36, text=f"<b>{amount} BTC</b><br>{levels}", showarrow=False,
                              font=dict(size=10, color=BLUE), visible=t <= now))
        listed = []
        for i, ((v, u, t), d) in enumerate(sorted(best["moves"].items(), key=lambda m: m[0][2]), start=1):
            shown = t < now                                  # transfers as numbered arrows to the next hour
            notes.append(dict(x=t + 1, y=row[u], ax=t, ay=row[v], xref="x", yref="y", axref="x", ayref="y",
                              showarrow=True, arrowhead=3, arrowsize=1.1, arrowwidth=2.5, arrowcolor=BLUE,
                              standoff=12, startstandoff=12, text="", visible=shown))
            notes.append(dict(x=t + 0.5, y=(row[v] + row[u]) / 2, showarrow=False, text=f"<b>{i}</b>",
                              font=dict(size=11, color="white"), bgcolor=BLUE, borderpad=3, visible=shown))
            if shown:
                listed.append(f"<b>{i}</b>  {hour_label[t]}: {money(d)} {v} to {u}, fee ${TRANSFER_FEE[(v, u)]:,.0f}")
        notes.append(dict(x=0, y=1.0, xref="paper", yref="paper", xanchor="left", yanchor="bottom", align="left",
                          showarrow=False, font=dict(size=12, color=INK),
                          text="<b>Transfers</b><br>" + ("<br>".join(listed) if listed else "none yet")))
        column = [dict(type="rect", x0=now - 0.45, x1=now + 0.45, y0=0.4, y1=len(EXCHANGES) + 0.6,
                       fillcolor=PALE, line=dict(width=0), layer="below")]
        return nodes, notes, column

    frames = []
    for now in ROUNDS:
        nodes, notes, column = frame_parts(now)
        frames.append(go.Frame(name=str(now), data=[nodes], layout=dict(annotations=notes, shapes=column)))

    saved = base["cost"] - best["cost"]
    nodes, notes, column = frame_parts(len(ROUNDS))        # first view = the whole day
    fig = go.Figure(data=[nodes], frames=frames)
    fig.update_layout(
        title=dict(text=f"<b>{start.strftime('%a %b %d, %Y')}</b> snapshot: buy {goal:g} BTC, refill rate {rho:g}<br>"
                        f"Smart plan {money(best['cost'])}   vs   Coinbase only {money(base['cost'])}   =   "
                        f"<b>saved ${saved:,.0f}</b>",
                   x=0.01, y=0.985, yanchor="top", font=dict(size=15, color=INK)),
        annotations=notes, shapes=column, height=600 + 18 * len(best["moves"]), plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Arial", color=INK), showlegend=False, margin=dict(l=90, r=20, t=110 + 18 * len(best["moves"]), b=110),
        xaxis=dict(tickvals=ROUNDS, ticktext=[hour_label[t] for t in ROUNDS], range=[0.4, len(ROUNDS) + 0.6],
                   showgrid=False, zeroline=False, fixedrange=True),
        yaxis=dict(tickvals=[row[v] for v in EXCHANGES], ticktext=[f"<b>{v}</b>" for v in EXCHANGES],
                   range=[0.4, len(EXCHANGES) + 0.6], showgrid=True, gridcolor="#eef1f5", zeroline=False, fixedrange=True),
        updatemenus=[dict(type="buttons", x=0, y=-0.12, xanchor="left", showactive=False, buttons=[
            dict(label="Play", method="animate",
                 args=[None, dict(frame=dict(duration=1100, redraw=True), transition=dict(duration=0), fromcurrent=False)]),
            dict(label="Pause", method="animate",
                 args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(active=len(ROUNDS) - 1, x=0.12, y=-0.08, len=0.88, currentvalue=dict(prefix="Hour: "),
                      steps=[dict(label=hour_label[t], method="animate",
                                  args=[[str(t)], dict(frame=dict(duration=0, redraw=True), mode="immediate")])
                             for t in ROUNDS])])
    return fig


# ---- find the 9 am snapshot for the chosen day, solve, and draw ----
matches = [s for s in SNAPSHOTS if s.startswith(str(DAY))]
if not matches:
    print(f"No snapshot for {DAY}. Days available:", ", ".join(sorted({s[:10] for s in SNAPSHOTS})))
else:
    name = matches[0]
    books = make_books(name)                       # the model reads this global
    best, base = run(BTC_TO_BUY, REFILL_RATE)
    if best is None or best["status"] != "Optimal":
        print("No plan: Coinbase alone (or all 4 exchanges) cannot supply that much BTC in this snapshot.")
        print("Try a smaller order or a higher refill rate.")
    else:
        build_figure(best, base, name, BTC_TO_BUY, REFILL_RATE).show()
        show(best, base)                           # path list and cost breakdown from Cell 6
    books = make_books(SNAPSHOT)                   # put the other cells back on their snapshot


# %% CELL 10 - Data collection: take a live snapshot (optional) ------------------------------
# This is how our data was collected. GitHub runs the same steps (collect_books.py and
# make_levels_csv.py in the repo) automatically at exactly 9:00 am Eastern every day; this cell
# runs them once, right now, so you can see the whole pipeline in the notebook.
#   Step 1: download each exchange's public order book (no account or API key needed)
#   Step 2: keep the sell orders (asks) within 2% above the mid price
#   Step 3: group them into 10 price levels, each 0.1% wide, and add up q (dollars for sale)
# The numbers are from the moment you run it, not 9 am, so the results in the paper still use
# the 9 am snapshots. To run the model on this live snapshot: set SNAPSHOT = LIVE_NAME, then
# run Cells 4 and 6 again.

import datetime
import requests

KEEP = 0.02        # keep sell orders up to 2% above the mid price
BAND = 0.001       # each price level is 0.1% wide


def get(url):
    r = requests.get(url, timeout=30, headers={"User-Agent": "ien441-class-project"})
    r.raise_for_status()
    return r.json()


# each exchange's public order book page has a different format; each function returns
# bids and asks as lists of (price in $, BTC for sale)
def coinbase():
    b = get("https://api.exchange.coinbase.com/products/BTC-USD/book?level=2")
    return [(float(p), float(s)) for p, s, _ in b["bids"]], [(float(p), float(s)) for p, s, _ in b["asks"]]

def kraken():
    b = list(get("https://api.kraken.com/0/public/Depth?pair=XBTUSD&count=500")["result"].values())[0]
    return [(float(p), float(s)) for p, s, _ in b["bids"]], [(float(p), float(s)) for p, s, _ in b["asks"]]

def gemini():
    b = get("https://api.gemini.com/v1/book/btcusd?limit_bids=50&limit_asks=0")
    return ([(float(o["price"]), float(o["amount"])) for o in b["bids"]],
            [(float(o["price"]), float(o["amount"])) for o in b["asks"]])

def bitstamp():
    b = get("https://www.bitstamp.net/api/v2/order_book/btcusd/")
    return [(float(p), float(s)) for p, s in b["bids"]], [(float(p), float(s)) for p, s in b["asks"]]


now = datetime.datetime.now(datetime.timezone.utc)
LIVE_NAME = "live_" + now.strftime("%Y-%m-%d_%H%M")
rows = []
for name, fetch in [("Coinbase", coinbase), ("Kraken", kraken), ("Gemini", gemini), ("Bitstamp", bitstamp)]:
    try:
        bids, asks = fetch()
    except Exception as e:
        print(f"{name:9s} FAILED: {e}")             # one exchange down: keep going with the others
        continue
    mid = (max(p for p, s in bids) + min(p for p, s in asks)) / 2   # halfway between best bid and best ask
    asks = [(p, s) for p, s in asks if p <= mid * (1 + KEEP)]      # Step 2
    for k in range(1, 11):                                            # Step 3
        low, high = mid * (1 + BAND * (k - 1)), mid * (1 + BAND * k)
        level = [(p, s) for p, s in asks if low <= p < high]
        dollars = sum(p * s for p, s in level)
        btc = sum(s for p, s in level)
        rows.append({"snapshot": LIVE_NAME, "time_utc": now.isoformat(timespec="seconds"), "exchange": name,
                     "mid": round(mid, 2), "level": k, "low_price": round(low, 2), "high_price": round(high, 2),
                     "q_dollars": round(dollars, 2), "btc_for_sale": round(btc, 6),
                     "avg_price": round(dollars / btc, 2) if btc > 0 else round((low + high) / 2, 2)})
    print(f"{name:9s} mid ${mid:,.2f}   {len(asks):4d} sell orders within 2%   ${sum(p*s for p, s in asks)/1e6:,.1f}M for sale")

live = pd.DataFrame(rows)
if live.empty:
    print("\nNo exchange answered. Check the internet connection and run this cell again.")
else:
    live.to_csv("live_levels.csv", index=False)   # same columns as levels.csv
    table = live.pivot(index="level", columns="exchange", values="q_dollars") / 1e6
    print(f"\nLive snapshot {LIVE_NAME} (UTC): dollars for sale at each level ($ millions)")
    print(table.reindex(columns=[v for v in EXCHANGES if v in table.columns]).round(2))
    missing = [v for v in EXCHANGES if v not in set(live["exchange"])]
    if missing:                                   # the model needs all 4 order books
        print(f"\n{', '.join(missing)} did not answer, so this snapshot is not added to the model. Run the cell again.")
    else:
        levels_df = pd.concat([levels_df, live], ignore_index=True)
        SNAPSHOTS = sorted(levels_df["snapshot"].unique())
        print("\nSaved as live_levels.csv. To run the model on it: SNAPSHOT = LIVE_NAME, then run Cells 4 and 6.")
