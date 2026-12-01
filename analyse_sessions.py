"""
Turn every participant's three session files into one results table.

Reads participants/<ID>/session_*.txt, decodes the "stat" numbers
(0 = normal, 1 = easy, 3 = hard), and:
  1. saves results_sessions.csv: one row per participant per game
  2. prints a summary for each game (A, B, C)
  3. prints what Game B did for each person, life by life
  4. prints the ground-truth check: did people who did well in Game A
     (normal speed for everyone) get put on hard more often in Game B?

Run from the project folder:
    python analyse_sessions.py
"""

import csv
import glob
import os
import re

STAT_NAMES = {"0": "normal", "1": "easy", "3": "hard"}
LIFE_LINE = re.compile(r"^(\d+)(?:st|nd|rd|th) life (duration|points|pellets eaten|stat): (.*)$")


def to_seconds(mmss):
    m, s = mmss.strip().split(":")
    return int(m) * 60 + int(s)


def read_session(path):
    info = {"lives": {}}
    with open(path) as fh:
        for raw in fh:
            line = raw.strip()
            if line.startswith("Game:"):
                info["game"] = line.split(":", 1)[1].strip()
            elif line.startswith("Final score:"):
                info["score"] = int(line.split(":", 1)[1])
            elif line.startswith("Result:"):
                info["result"] = line.split(":", 1)[1].strip()
            else:
                m = LIFE_LINE.match(line)
                if m:
                    n, field, value = int(m.group(1)), m.group(2), m.group(3).strip()
                    life = info["lives"].setdefault(n, {})
                    if field == "duration":
                        life["seconds"] = to_seconds(value)
                    elif field == "points":
                        life["points"] = int(value)
                    elif field == "pellets eaten":
                        life["pellets"] = int(value)
                    elif field == "stat":
                        life["speed"] = STAT_NAMES.get(value, "?" + value)
    info["lives"] = [info["lives"][k] for k in sorted(info["lives"])]
    return info


def ranks(values):
    """Rank values 1..n (ties share the average rank)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    r = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    """Rank correlation: +1 = same order, 0 = no link, -1 = opposite order."""
    rx, ry = ranks(x), ranks(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = sum((a - mx) ** 2 for a in rx) ** 0.5
    sy = sum((b - my) ** 2 for b in ry) ** 0.5
    return cov / (sx * sy) if sx and sy else float("nan")


def main():
    people = {}
    for folder in sorted(glob.glob(os.path.join("participants", "*"))):
        pid = os.path.basename(folder)
        for path in glob.glob(os.path.join(folder, "session_*.txt")):
            s = read_session(path)
            people.setdefault(pid, {})[s["game"]] = s

    if not people:
        raise SystemExit("No participant folders found. Run this from the project folder.")

    # 1. one row per participant per game
    with open("results_sessions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["participant", "game", "final_score", "result", "lives",
                    "total_seconds", "total_pellets", "speeds_by_life",
                    "seconds_by_life", "points_by_life", "pellets_by_life"])
        for pid, games in people.items():
            for g in sorted(games):
                s = games[g]
                lv = s["lives"]
                w.writerow([pid, g, s["score"], s["result"], len(lv),
                            sum(l["seconds"] for l in lv), sum(l["pellets"] for l in lv),
                            " ".join(l["speed"] for l in lv),
                            " ".join(str(l["seconds"]) for l in lv),
                            " ".join(str(l["points"]) for l in lv),
                            " ".join(str(l["pellets"]) for l in lv)])
    print(f"Saved results_sessions.csv ({len(people)} participants)\n")

    missing = [pid for pid, g in people.items() if sorted(g) != ["A", "B", "C"]]
    if missing:
        print("CHECK: these participants don't have exactly one A, B and C:", ", ".join(missing), "\n")

    # 2. summary per game
    print("Per game (averages across participants):")
    print(f"  {'game':<6}{'people':>7}{'score':>9}{'seconds':>9}{'pellets':>9}{'cleared board':>15}")
    for g in ["A", "B", "C"]:
        rows = [games[g] for games in people.values() if g in games]
        if not rows:
            continue
        n = len(rows)
        score = sum(r["score"] for r in rows) / n
        secs = sum(sum(l["seconds"] for l in r["lives"]) for r in rows) / n
        pel = sum(sum(l["pellets"] for l in r["lives"]) for r in rows) / n
        won = sum(r["result"] == "board cleared" for r in rows)
        print(f"  {g:<6}{n:>7}{score:>9.0f}{secs:>9.0f}{pel:>9.0f}{won:>10} of {n}")

    # 3. what Game B did for each person
    print("\nGame B, speed of each life (life 1 is always normal):")
    hard_share, a_scores, ids = [], [], []
    for pid, games in people.items():
        if "B" not in games:
            continue
        speeds = [l["speed"] for l in games["B"]["lives"]]
        later = speeds[1:]
        share = later.count("hard") / len(later) if later else float("nan")
        print(f"  {pid:<8} {' -> '.join(speeds):<40} hard on {later.count('hard')} of {len(later)} later lives")
        if "A" in games and later:
            hard_share.append(share)
            a_scores.append(games["A"]["score"])
            ids.append(pid)

    # 4. ground-truth check
    print("\nDid stronger players get 'hard' more often in Game B?")
    print("  (Game A is normal speed for everyone, so its score is a rough skill measure)")
    for pid, a, h in sorted(zip(ids, a_scores, hard_share), key=lambda t: -t[1]):
        print(f"  {pid:<8} Game A score {a:>6}   hard in B: {100 * h:5.0f}% of later lives")
    if len(ids) >= 3:
        rho = spearman(a_scores, hard_share)
        print(f"\n  Rank correlation (Spearman): {rho:+.2f}")
        print("  +1 = best Game A players always got hard most often; 0 = no link; -1 = the reverse.")
        print(f"  With only {len(ids)} people, treat this as a hint, not proof.")


if __name__ == "__main__":
    main()
