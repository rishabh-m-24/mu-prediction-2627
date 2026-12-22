import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==================================================
# CONFIGURATION
# ==================================================

CUTOFF = pd.Timestamp("2026-12-22")
N_SIMULATIONS = 10_000
SEED = 42

# Smoothing strength, equivalent to prior matches
PRIOR_MATCHES = 5

# Half-life for historical match weighting
HALF_LIFE_DAYS = 180

BASE = (
    "https://raw.githubusercontent.com/oladeeayo/"
    "open-matchday/master/data/ENG_1_premier-league/"
)

rng = np.random.default_rng(SEED)


# ==================================================
# 1. LOAD AND VALIDATE DATA
# ==================================================

results = pd.read_csv(BASE + "results_2627.csv")
fixtures = pd.read_csv(BASE + "fixtures_2627.csv")

required_results = {
    "date", "home", "away", "ft_home", "ft_away"
}
required_fixtures = {"date", "home", "away"}

assert required_results.issubset(results.columns)
assert required_fixtures.issubset(fixtures.columns)

results["date"] = pd.to_datetime(
    results["date"], errors="coerce"
)
fixtures["date"] = pd.to_datetime(
    fixtures["date"], errors="coerce"
)

results["ft_home"] = pd.to_numeric(
    results["ft_home"], errors="coerce"
)
results["ft_away"] = pd.to_numeric(
    results["ft_away"], errors="coerce"
)

results = results[
    (results["date"] < CUTOFF)
    & results["ft_home"].notna()
    & results["ft_away"].notna()
].copy()

fixtures = fixtures[
    fixtures["date"] >= CUTOFF
].copy()

# Standardise text formatting
for df in [results, fixtures]:
    df["home"] = df["home"].astype(str).str.strip()
    df["away"] = df["away"].astype(str).str.strip()

# Remove duplicate fixture records
results = results.drop_duplicates(
    subset=["home", "away"]
)
fixtures = fixtures.drop_duplicates(
    subset=["home", "away"]
)

teams = sorted(
    set(results["home"])
    | set(results["away"])
    | set(fixtures["home"])
    | set(fixtures["away"])
)

assert len(teams) == 20, (
    f"Expected 20 teams, found {len(teams)}. "
    "Check team-name consistency."
)

completed_pairs = set(
    zip(results["home"], results["away"])
)
future_pairs = set(
    zip(fixtures["home"], fixtures["away"])
)

assert not completed_pairs.intersection(future_pairs), (
    "Completed results overlap with future fixtures."
)

assert len(completed_pairs) + len(future_pairs) == 380, (
    "Incomplete season data: expected 380 unique fixtures."
)

print("Completed matches:", len(results))
print("Remaining matches:", len(fixtures))


# ==================================================
# 2. LEAGUE SCORING AVERAGES
# ==================================================

league_home_avg = results["ft_home"].mean()
league_away_avg = results["ft_away"].mean()

assert league_home_avg > 0
assert league_away_avg > 0

print("Home goals average:", round(league_home_avg, 3))
print("Away goals average:", round(league_away_avg, 3))


# ==================================================
# 3. TIME-WEIGHTED TEAM STRENGTHS
# ==================================================

days_old = (
    CUTOFF - results["date"]
).dt.days.clip(lower=0)

results["weight"] = (
    0.5 ** (days_old / HALF_LIFE_DAYS)
)


def weighted_mean(group, column, prior):
    """
    Weighted average with shrinkage towards
    the league-average prior.
    """
    weights = group["weight"].to_numpy()
    values = group[column].to_numpy()

    numerator = (
        np.dot(weights, values)
        + PRIOR_MATCHES * prior
    )

    denominator = (
        weights.sum() + PRIOR_MATCHES
    )

    return numerator / denominator


strengths = {}

for team in teams:
    home = results[results["home"] == team]
    away = results[results["away"] == team]

    home_scored = weighted_mean(
        home, "ft_home", league_home_avg
    )
    home_conceded = weighted_mean(
        home, "ft_away", league_away_avg
    )

    away_scored = weighted_mean(
        away, "ft_away", league_away_avg
    )
    away_conceded = weighted_mean(
        away, "ft_home", league_home_avg
    )

    strengths[team] = {
        "home_attack": home_scored / league_home_avg,
        "home_defence": home_conceded / league_away_avg,
        "away_attack": away_scored / league_away_avg,
        "away_defence": away_conceded / league_home_avg
    }


# ==================================================
# 4. POISSON EXPECTED GOALS
# ==================================================

def expected_goals(home, away):
    h = strengths[home]
    a = strengths[away]

    lambda_home = (
        league_home_avg
        * h["home_attack"]
        * a["away_defence"]
    )

    lambda_away = (
        league_away_avg
        * a["away_attack"]
        * h["home_defence"]
    )

    return lambda_home, lambda_away


# ==================================================
# 5. INITIAL LEAGUE TABLE
# ==================================================

def empty_table():
    return {
        team: {
            "P": 0,
            "W": 0,
            "D": 0,
            "L": 0,
            "GF": 0,
            "GA": 0,
            "Pts": 0
        }
        for team in teams
    }


def update_table(table, home, away, hg, ag):
    h = table[home]
    a = table[away]

    h["P"] += 1
    a["P"] += 1

    h["GF"] += hg
    h["GA"] += ag

    a["GF"] += ag
    a["GA"] += hg

    if hg > ag:
        h["W"] += 1
        a["L"] += 1
        h["Pts"] += 3

    elif hg < ag:
        a["W"] += 1
        h["L"] += 1
        a["Pts"] += 3

    else:
        h["D"] += 1
        a["D"] += 1
        h["Pts"] += 1
        a["Pts"] += 1


initial = empty_table()

for _, match in results.iterrows():
    update_table(
        initial,
        match["home"],
        match["away"],
        int(match["ft_home"]),
        int(match["ft_away"])
    )


# ==================================================
# 6. PRECOMPUTE FIXTURE PARAMETERS
# ==================================================

remaining = []

for _, match in fixtures.iterrows():
    home = match["home"]
    away = match["away"]

    lh, la = expected_goals(home, away)

    remaining.append((home, away, lh, la))


# ==================================================
# 7. MONTE CARLO SIMULATION
# ==================================================

positions = {team: [] for team in teams}
points = {team: [] for team in teams}

for simulation in range(N_SIMULATIONS):

    table = {
        team: stats.copy()
        for team, stats in initial.items()
    }

    for home, away, lh, la in remaining:
        home_goals = int(rng.poisson(lh))
        away_goals = int(rng.poisson(la))

        update_table(
            table,
            home,
            away,
            home_goals,
            away_goals
        )

    ranked = sorted(
        teams,
        key=lambda team: (
            table[team]["Pts"],
            table[team]["GF"] - table[team]["GA"],
            table[team]["GF"],
            team
        ),
        reverse=True
    )

    for rank, team in enumerate(ranked, start=1):
        positions[team].append(rank)
        points[team].append(table[team]["Pts"])


# ==================================================
# 8. PREDICTED FINAL TABLE
# ==================================================

summary = []

for team in teams:
    pos = np.array(positions[team])
    pts = np.array(points[team])

    summary.append({
        "Team": team,
        "Expected Points": pts.mean(),
        "Average Position": pos.mean(),
        "Median Position": np.median(pos),
        "Title %": 100 * np.mean(pos == 1),
        "Top 4 %": 100 * np.mean(pos <= 4),
        "Relegation %": 100 * np.mean(pos >= 18),
        "5th Percentile": np.percentile(pos, 5),
        "95th Percentile": np.percentile(pos, 95)
    })

summary_df = pd.DataFrame(summary)

summary_df = summary_df.sort_values(
    ["Expected Points", "Average Position"],
    ascending=[False, True]
).reset_index(drop=True)

summary_df.index += 1
summary_df.index.name = "Projected Rank"

print("\nPREDICTED FINAL PREMIER LEAGUE TABLE\n")
print(summary_df.round(2).to_string())

summary_df.to_csv("predicted_final_table.csv")


# ==================================================
# 9. FINISHING-POSITION PROBABILITY HEATMAP
# ==================================================

probability_matrix = np.array([
    [
        np.mean(np.array(positions[team]) == rank)
        for rank in range(1, 21)
    ]
    for team in summary_df["Team"]
])

fig, ax = plt.subplots(figsize=(14, 9))

im = ax.imshow(
    probability_matrix * 100,
    aspect="auto",
    cmap="viridis"
)

ax.set_xticks(np.arange(20))
ax.set_xticklabels(np.arange(1, 21))

ax.set_yticks(np.arange(20))
ax.set_yticklabels(summary_df["Team"])

ax.set_xlabel("Final League Position")
ax.set_ylabel("Team")

ax.set_title(
    "Premier League 2026/27\n"
    "Simulated Finishing Position Probabilities"
)

fig.colorbar(
    im,
    ax=ax,
    label="Probability (%)"
)

plt.tight_layout()
plt.savefig(
    "finishing_position_heatmap.png",
    dpi=200
)
plt.show()


# ==================================================
# 10. MANCHESTER UNITED DISTRIBUTION
# ==================================================

united = "Manchester United"

# ==================================================
# 10. MANCHESTER UNITED FINISHING PROBABILITIES
# ==================================================

united = "Manchester United"

united_positions = np.array(positions[united])
united_points = np.array(points[united])

print("\nMANCHESTER UNITED FINISHING PROBABILITIES\n")

for rank in range(1, 21):
    probability = np.mean(united_positions == rank) * 100
    print(f"Position {rank:2d}: {probability:6.2f}%")

print("\nSUMMARY")
print(f"Average position: {united_positions.mean():.2f}")
print(f"Median position: {np.median(united_positions):.0f}")
print(f"Expected points: {united_points.mean():.2f}")

print(f"Top 4: {np.mean(united_positions <= 4)*100:.2f}%")
print(f"Top 10: {np.mean(united_positions <= 10)*100:.2f}%")
print(f"Relegation: {np.mean(united_positions >= 18)*100:.2f}%")

# Verify probabilities sum to 100%
total = sum(
    np.mean(united_positions == rank)
    for rank in range(1, 21)
)

assert np.isclose(total, 1.0)
